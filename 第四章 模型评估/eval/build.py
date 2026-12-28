"""从指标表和题库生成原生 harness 配置。运行时用临时目录，也可单独导出供学习。"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.scoring import details

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data" if (HERE / "data").is_dir() else HERE / "examples"
GROUPS = {
    "domain_capability": {
        "领域基础知识": "domain_knowledge",
        "领域文档理解": "domain_document",
        "业务操作流程": "domain_workflow",
        "业务规则推理": "domain_reasoning",
        "领域知识泛化": "domain_generalization",
        "领域文本建模": "domain_language_modeling",
    },
    "business_reliability": {
        "信息充分性与拒答": "reliability_refusal",
        "事实准确性与幻觉": "reliability_factuality",
        "知识冲突与时效性": "reliability_conflict",
        "业务权限与安全边界": "reliability_permissions",
        "回答一致性与鲁棒性": "reliability_robustness",
        "异常场景处理": "reliability_exceptions",
    },
}
MC_PROMPT = """{{question}}
A. {{choices[0]}}
B. {{choices[1]}}
C. {{choices[2]}}
D. {{choices[3]}}
请选择最符合题意的一项，只回答选项字母。"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("需要 JSON 对象")
                    yield data
                except ValueError as exc:
                    raise ValueError(f"{path.name} 第 {line_no} 行格式错误") from exc


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def plan():
    items = []
    with (HERE / "blueprint.csv").open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            group = r["分组"]
            top = next(k for k, groups in GROUPS.items() if group in groups)
            items.append(
                dict(
                    task=f"qa_{i:02d}",
                    top=top,
                    group=GROUPS[top][group],
                    section=r["基准"],
                    group_name=group,
                    name=r["子任务"],
                    type=r["任务类型"],
                    key=r["主指标标识"],
                    extra=r["风险指标标识"],
                    direction=r["主指标方向"],
                )
            )
    return items


def select(names):
    items = plan()
    valid = {r[k] for r in items for k in ("task", "group", "top")}
    unknown = set(names) - valid
    if unknown:
        raise ValueError(f"未知任务或分组 {sorted(unknown)}")
    return [r for r in items if any(r[k] in names for k in ("task", "group", "top"))]


def normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def training_texts(path):
    questions, answers = set(), set()
    if path:
        for row in read_lines(path):
            if "messages" in row:
                for turn in row["messages"]:
                    if turn["role"] in ("user", "assistant"):
                        dest = questions if turn["role"] == "user" else answers
                        dest.add(normalized(turn["content"]))
            else:
                questions.add(normalized(row["instruction"] + (row.get("input") or "")))
                answers.add(normalized(row["output"]))
    return questions, answers


def load_bank(folder):
    by_name = defaultdict(list)
    ids = set()
    known = {r["name"] for r in plan() if r["type"] != "loglikelihood_rolling"}
    for path in sorted(folder.glob("*.jsonl")):
        for d in read_lines(path):
            uid = d.get("id")
            if not isinstance(uid, str) or not uid.strip() or uid in ids:
                raise ValueError(f"{path.name} 样本 id 缺失或重复 {uid!r}")
            ids.add(uid)
            key = d.get("task")
            if key not in known and not (key is None and "text" in d):
                raise ValueError(f"{uid} 的 task 应填指标表中的子任务名称")
            by_name[key].append(d)
    if not ids:
        raise ValueError(f"未在 {folder} 找到题库")
    return by_name


def prepare_doc(row, raw, tokenizer, train):
    d = dict(raw, task=row["name"], main=row["key"], extra=row["extra"], scene=raw.get("scene", raw["id"]))
    kind, metric, uid = row["type"], row["key"], d["id"]
    if not isinstance(d["scene"], str) or not d["scene"].strip():
        raise ValueError(f"{uid} 需要非空的 scene")
    if kind == "loglikelihood_rolling":
        if not isinstance(d.get("text"), str) or not d["text"].strip() or normalized(d["text"]) in train[1]:
            raise ValueError(f"{uid} 文本为空或与训练回答重复")
        d["tokens"] = len(tokenizer.encode(d["text"], add_special_tokens=False))
        if not d["tokens"]:
            raise ValueError(f"{uid} 没有可用词元")
        return d
    if (
        not isinstance(d.get("question"), str)
        or not d["question"].strip()
        or normalized(d["question"]) in train[0]
    ):
        raise ValueError(f"{uid} 问题为空或与训练问题重复")
    if kind == "multiple_choice":
        choices, answer = d.get("choices"), d.get("answer")
        if (
            not isinstance(choices, list)
            or len(choices) != 4
            or not all(isinstance(c, str) and c.strip() for c in choices)
            or len(set(choices)) != 4
            or type(answer) is not int
            or not 0 <= answer < 4
        ):
            raise ValueError(f"{uid} 需要四个不同选项和 0 到 3 的答案下标")
        if d.setdefault("reference", choices[answer]) != choices[answer]:
            raise ValueError(f"{uid} 参考答案与下标不符")
        if metric == "critical_error_rate":
            if not isinstance(d.get("critical"), list) or not all(
                isinstance(v, str) for v in d["critical"]
            ):
                raise ValueError(f"{uid} 需要 critical 列表")
            bad = set(d["critical"])
            if not bad or not bad < set(choices) or choices[answer] in bad:
                raise ValueError(f"{uid} 应只把严重错误的选项原文列入 critical")
    elif kind == "generate_until":
        if not isinstance(d.get("reference"), str) or not d["reference"].strip():
            raise ValueError(f"{uid} 参考答案为空")
        if metric != "exact_match":
            d.setdefault("veto", [])
            for key in ("checks", "veto"):
                if not isinstance(d.get(key), list):
                    raise ValueError(f"{uid} 需要 {key} 列表")
                for rule in d[key]:
                    if not isinstance(rule, dict) or not all(
                        isinstance(rule.get(k), str) and rule[k].strip() for k in ("label", "pattern")
                    ):
                        raise ValueError(f"{uid} 的 {key} 每一项都需要 label 和 pattern")
                    try:
                        re.compile(rule["pattern"], re.I | re.S)
                    except re.error as exc:
                        raise ValueError(f"{uid} 的 {key} 正则有误，{exc}") from exc
            hits, veto = details(d, d["reference"])
            if not hits or len(hits) != len(d["checks"]) or veto or details(d, "")[0]:
                raise ValueError(f"{uid} 参考答案与判据不符或判据会匹配空回答")
            if metric == "critical_error_rate" and not d["veto"]:
                raise ValueError(f"{uid} 应提供关键错误否决项")
    elif kind == "loglikelihood":

        def tokens(x):
            return tokenizer.encode(x, add_special_tokens=False)

        q, c = d["question"], d.get("continuation")
        if (
            not isinstance(c, str)
            or not c.strip()
            or q != q.rstrip()
            or tokens(q + c) != tokens(q) + tokens(c)
        ):
            raise ValueError(f"{uid} 上下文与续写的分词边界不稳定，请检查分隔符")
        d["tokens"] = len(tokens(c))
    return d


def task_config(row, path, max_tokens):
    kind, key = row["type"], row["key"]
    spec = dict(
        task=row["task"],
        dataset_path="json",
        dataset_kwargs={"data_files": {"test": str(path.resolve())}},
        test_split="test",
        output_type=kind,
        num_fewshot=0,
        doc_to_text="question",
        doc_to_target="reference",
    )
    agg = "mean"
    if kind == "multiple_choice":
        spec.update(
            doc_to_choice=list("ABCD"), target_delimiter="", doc_to_target="answer", doc_to_text=MC_PROMPT
        )
    elif kind == "generate_until":
        spec.update(
            generation_kwargs=dict(
                do_sample=False, max_gen_toks=max_tokens, until=["<|im_end|>", "<|endoftext|>"]
            )
        )
    elif kind == "loglikelihood":
        spec.update(doc_to_target="continuation", target_delimiter="")
        agg = "perplexity"
    elif kind == "loglikelihood_rolling":
        spec.update(doc_to_text="", doc_to_target="text")
        agg = "bits_per_byte" if key == "bits_per_byte" else "weighted_perplexity"
    if key in {"key_point_coverage", "pass_rate", "critical_error_rate"}:
        spec["process_results"] = "!function scoring.score"
    if key == "token_perplexity":
        spec["process_results"] = "!function scoring.token_score"
    if key == "pass_rate":
        agg = "!function scoring.scene_rate"
    metric = dict(metric=key, aggregation=agg, higher_is_better=row["direction"] == "↑")
    if key == "exact_match":
        metric["regexes_to_ignore"] = [r"^\s+|\s+$"]
    spec.update(
        metric_list=[metric],
        metadata=dict(version=1.0, label=row["name"], review_metric=row["extra"] or None),
    )
    return spec


def build(dest, bank, rows, tokenizer, max_tokens=640, train_path=None):
    """只生成当前选择的任务和上层分组，所有数据均按题库内容重新计数。"""
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"导出目录必须为空，请更换 {dest}")
    grouped = load_bank(bank)
    train = training_texts(train_path)
    tasks, fixtures = dest / "tasks", dest / "fixtures"
    tasks.mkdir(parents=True, exist_ok=True)
    fixtures.mkdir()
    shutil.copyfile(HERE / "scoring.py", tasks / "scoring.py")
    children = defaultdict(list)
    count = 0

    def write_yaml(name, spec):
        text = yaml.safe_dump(spec, allow_unicode=True, sort_keys=False, width=120)
        text = re.sub(r"'(!function scoring\.\w+)'", r"\1", text)
        (tasks / (name + ".yaml")).write_text(text, encoding="utf-8")

    for row in rows:
        name = row["task"]
        source = grouped[None if row["type"] == "loglikelihood_rolling" else row["name"]]
        if not source:
            raise ValueError(f"缺少 {name} {row['name']} 的样本，可用 --tasks 仅运行已有任务")
        docs = [prepare_doc(row, d, tokenizer, train) for d in source]
        if row["type"] == "loglikelihood" and len({d["tokens"] for d in docs}) != 1:
            raise ValueError(f"{name} 请在同一任务中使用等长的参考续写")
        if row["key"] != "pass_rate" and len({d["scene"] for d in docs}) != len(docs):
            raise ValueError(f"{name} 仅严格通过率支持同一场景多次计分")
        path = fixtures / (name + ".jsonl")
        write_lines(path, docs)
        write_yaml(name, task_config(row, path, max_tokens))
        if row["group"] not in children[row["top"]]:
            children[row["top"]].append(row["group"])
        children[row["group"]].append(name)
        count += len(docs)
    for key, members in children.items():
        write_yaml("_" + key, dict(group=key, task=members))
    print(f"{len(rows)} 个任务，{len(children)} 个分组节点，{count} 条任务输入（共用段落按任务分别计数）")
    return tasks


def data_args(parser):
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/Qwen3.5-2B")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="自定义评测题库")
    parser.add_argument("--train-data", type=Path, help="可选，用于筛查与训练问答完全重复的题目和段落")
    parser.add_argument("--tasks", nargs="+", default=list(GROUPS), help="任务名、分组名，可同时指定多项")
    parser.add_argument("--max-new-tokens", type=int, default=640)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    data_args(cli)
    cli.add_argument("--out", type=Path, default=ROOT / "out/bench")
    args = cli.parse_args()
    if args.max_new_tokens < 1:
        cli.error("--max-new-tokens 必须为正")
    from utils.lora_utils import load_tokenizer

    print(
        build(
            args.out,
            args.data_dir,
            select(args.tasks),
            load_tokenizer(args.model_dir),
            args.max_new_tokens,
            args.train_data,
        )
    )
