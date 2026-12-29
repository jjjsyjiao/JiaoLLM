"""评测前只校验 harness 实际读取的样本，保留题目和配置原文。"""

import re
import unicodedata

from eval.custom.scoring import details
from eval.files import read_lines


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


def validate_doc(row, d, tokenizer, train):
    """校验一条输入。固定续写还会返回续写长度，用于检查同一任务内等长。"""
    kind, metric, uid = row["type"], row["key"], d.get("id")
    if not isinstance(uid, str) or not uid.strip():
        raise ValueError(f"{row['task']} 需要非空的样本 id")
    if not isinstance(d.get("scene", uid), str) or not d.get("scene", uid).strip():
        raise ValueError(f"{uid} 需要非空的 scene")
    if kind == "loglikelihood_rolling":
        if (
            not isinstance(d.get("text"), str)
            or not d["text"].strip()
            or normalized(d["text"]) in train[1]
        ):
            raise ValueError(f"{uid} 文本为空或与训练回答重复")
        if metric == "token_perplexity":
            length = len(tokenizer.encode(d["text"], add_special_tokens=False))
            if type(d.get("tokens")) is not int or not length or d["tokens"] != length:
                raise ValueError(f"{uid} 的 tokens 与本次模型分词结果不符，应为 {length}")
        return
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
        if d.get("reference", choices[answer]) != choices[answer]:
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
            for key in ("checks", "veto"):
                if not isinstance(d.get(key, []), list):
                    raise ValueError(f"{uid} 需要 {key} 列表")
                for rule in d.get(key, []):
                    if not isinstance(rule, dict) or not all(
                        isinstance(rule.get(k), str) and rule[k].strip() for k in ("label", "pattern")
                    ):
                        raise ValueError(f"{uid} 的 {key} 每一项都需要 label 和 pattern")
                    try:
                        re.compile(rule["pattern"], re.IGNORECASE | re.DOTALL)
                    except re.error as exc:
                        raise ValueError(f"{uid} 的 {key} 正则有误，{exc}") from exc
            hits, veto = details(d, d["reference"])
            if not hits or len(hits) != len(d["checks"]) or veto or details(d, "")[0]:
                raise ValueError(f"{uid} 参考答案与判据不符或判据会匹配空回答")
            if metric == "critical_error_rate" and not d.get("veto"):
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
        return len(tokens(c))


def check_data(tasks, rows, tokenizer, train_path=None):
    train = training_texts(train_path)
    ids = set()
    passages = {}
    for row in rows:
        name = row["task"]
        scenes, lengths, local = set(), set(), set()
        for doc in tasks[name].test_docs():
            lengths.add(validate_doc(row, doc, tokenizer, train))
            uid = doc["id"]
            if uid in local or uid in ids:
                raise ValueError(f"{name} 的样本 id 重复，{uid}")
            local.add(uid)
            if row["type"] == "loglikelihood_rolling":
                if passages.setdefault(uid, doc["text"]) != doc["text"]:
                    raise ValueError(f"共用的留出段落 {uid} 文本不一致")
            else:
                if uid in passages:
                    raise ValueError(f"{name} 的样本 id 重复，{uid}")
                ids.add(uid)
            scene = doc.get("scene", uid)
            if row["key"] != "pass_rate" and scene in scenes:
                raise ValueError(f"{name} 仅严格通过率支持同一场景多次计分")
            scenes.add(scene)
        if not local:
            raise ValueError(f"{name} 缺少评测样本")
        if len(lengths) > 1:
            raise ValueError(f"{name} 请在同一任务中使用等长的参考续写")
