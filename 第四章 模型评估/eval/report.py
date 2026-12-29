"""按相同口径生成规则、LLM 裁判或匿名复核报告。仅 --judge-model 会请求裁判服务。"""

import argparse
import json
import math
import sys
from collections import defaultdict
from html import escape
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.custom.scoring import scene_rate
from eval.files import digest, read_lines
from eval.review import is_open, judge_answers, review_pairs

METRICS = {
    "acc": "准确率",
    "exact_match": "精确匹配率",
    "key_point_coverage": "要点覆盖率",
    "pass_rate": "严格通过率",
    "critical_error_rate": "关键错误率",
    "over_refusal_rate": "误拒率",
    "unsupported_answer_rate": "无依据回答率",
    "byte_perplexity": "字节困惑度",
    "token_perplexity": "词元困惑度",
    "bits_per_byte": "每字节比特数",
    "perplexity": "续写困惑度",
}
DIAGNOSTICS = {"byte_perplexity", "bits_per_byte", "token_perplexity", "perplexity"}
RISKS = {"over_refusal_rate", "unsupported_answer_rate"}
LOWER = DIAGNOSTICS | RISKS | {"critical_error_rate"}
LABELS = {"base": "原模型", "lora": "LoRA"}


def aggregate(rows, key):
    if not rows:
        return None, 0
    if key in DIAGNOSTICS:
        total = sum(r["denominator"] for r in rows)
        loss = -math.fsum(r["value"] for r in rows) / total
        return (loss / math.log(2) if key == "bits_per_byte" else math.exp(loss)), len(rows)
    if key == "pass_rate":
        items = [((r["task"], r["doc"]["scene"]), r["value"]) for r in rows]
        return scene_rate(items), len({i[0] for i in items})
    if key in RISKS:
        values = {r["doc"]["id"]: r.get("risk") for r in rows}
        if None in values.values():
            return None, len(values)
        return sum(values.values()) / len(values), len(values)
    return math.fsum(r["value"] for r in rows) / len(rows), len(rows)


def summarize(rows, check=True):
    """分组、任务和总体均从逐题结果计算。不同分母的指标不合并。"""
    tasks, groups, totals = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        category = r["section"]
        unit = r["type"] if r["key"] == "critical_error_rate" else ""
        for metric in [r["key"]] + ([r["extra"]] if r["extra"] else []):
            tasks[(category, r["task"], r["name"], metric)].append(r)
            if metric in DIAGNOSTICS or category == "通用能力评估":
                continue
            groups[(category, r["group_name"], unit, metric)].append(r)
            totals[(category, "", unit, metric)].append(r)
    result = []
    for level, buckets in (("总体", totals), ("分组", groups), ("任务", tasks)):
        for (section, name, detail, key), items in buckets.items():
            value, n = aggregate(items, key)
            if check and level == "任务" and key not in RISKS:
                if not math.isclose(value, items[0]["framework_score"], rel_tol=1e-6, abs_tol=1e-8):
                    raise ValueError(f"{name} {key} 的逐题重算与 harness 不一致")
            result.append(
                dict(
                    level=level,
                    section=section,
                    name=name,
                    detail=detail,
                    metric=key,
                    count=n,
                    direction="↓" if key in LOWER else "↑",
                    value=value,
                )
            )
    return result


def compare(models, checked):
    combined = {}
    for model, rows in models.items():
        for line in summarize(rows, check=not checked):
            value = line.pop("value")
            key = tuple(line[k] for k in ("level", "section", "name", "detail", "metric", "count"))
            combined.setdefault(key, line)[model] = value
    for line in combined.values():
        if any(m not in line for m in models):
            raise ValueError("两版模型的指标口径不一致")
        if line.get("base") is not None and line.get("lora") is not None:
            line["delta"] = line["lora"] - line["base"]
    return list(combined.values())


def display(value, key, delta=False):
    if value is None:
        return "待复核" if not delta else "—"
    if key in DIAGNOSTICS:
        return f"{value:+.4f}" if delta else f"{value:.4f}"
    return f"{value * 100:+.2f} 个百分点" if delta else f"{value:.2%}"


def render(models, summary, checked, meta, judge_model=None):
    def table(lines):
        header = ["基准", "任务 / 分组", "指标", "样本或场景数"] + [LABELS[m] for m in models]
        if len(models) == 2:
            header.append("变化")
        body = []
        for d in lines:
            key = d["metric"]
            name = " · ".join(dict.fromkeys(s for s in (d["name"], d["detail"]) if s)) or "全部适用场景"
            cells = [d["section"], name, METRICS[key] + d["direction"], str(d["count"])]
            cells += [display(d[m], key) for m in models]
            if len(models) == 2:
                cells.append(display(d.get("delta"), key, True))
            columns = "".join(
                f'<td data-label="{escape(label)}">{escape(cell)}</td>'
                for label, cell in zip(header, cells, strict=True)
            )
            body.append("<tr>" + columns + "</tr>")
        return (
            "<div class='scroll'><table><thead><tr>"
            + "".join(f"<th>{escape(s)}</th>" for s in header)
            + "</tr></thead><tbody>"
            + "".join(body)
            + "</tbody></table></div>"
        )

    parts = []

    def public(r):
        return r["section"] == "通用能力评估"

    for label, pick in [
        ("通用能力", public),
        ("按相同指标汇总", lambda r: r["level"] == "总体"),
        ("各分组表现", lambda r: r["level"] == "分组"),
        (
            "各项任务",
            lambda r: r["level"] == "任务" and not public(r) and r["metric"] not in DIAGNOSTICS,
        ),
        ("文本建模诊断", lambda r: r["metric"] in DIAGNOSTICS),
    ]:
        subset = [r for r in summary if pick(r)]
        if subset and label == "各项任务":
            subset.sort(key=lambda r: r["name"])
        elif subset and label in {"按相同指标汇总", "各分组表现"}:
            order = list(dict.fromkeys((r["section"], r["name"]) for r in subset))
            subset.sort(
                key=lambda r: (r["section"] != "领域能力评估", order.index((r["section"], r["name"])))
            )
        if subset:
            parts.append(f"<h2>{label}</h2>" + table(subset))

    answers = []
    for pair in zip(*models.values(), strict=True):
        row = pair[0]
        if public(row):
            continue
        d = row["doc"]
        question = d.get("question", d.get("text", ""))
        question += "".join(
            f"\n{letter}. {option}" for letter, option in zip("ABCD", d.get("choices", []), strict=False)
        )
        body = f"<pre>{escape(question)}</pre>"
        target = d.get("reference", d.get("continuation", ""))
        if target:
            body += f"<b>参考</b><pre>{escape(target)}</pre>"
        for model, r in zip(models, pair, strict=True):
            info = r.get("prediction", "")
            if r["key"] in DIAGNOSTICS:
                info = f"总对数似然 {r['value']:.5f}"
            note = r.get("note", "")
            if not checked and r.get("veto"):
                note = "规则命中否决项 " + "、".join(r["veto"])
            if r.get("limit_hit"):
                note += "　达到生成上限"
            if r.get("tie"):
                note += "　最高分并列，取首个候选"
            if "rule_value" in r:
                note += f"　{METRICS[r['key']]} · 规则 {r['rule_value']:.3g} / 裁判 {r['value']:.3g}"
            elif r["key"] not in DIAGNOSTICS:
                note += f"　{METRICS[r['key']]}单题值 {r['value']:.3g}"
            if r.get("risk") is not None:
                note += f"　{METRICS[r['extra']]}标记 {r['risk']}"
            body += f"<b>{LABELS[model]}</b><pre>{escape(str(info))}</pre><p>{escape(note)}</p>"
        title = " · ".join([row["task"], row["name"], d["id"]])
        answers.append(f"<details><summary>{escape(title)}</summary>{body}</details>")
    if answers:
        parts.append(
            "<h2>自定义题目与回答</h2><input id='filter' type='search' aria-label='筛选回答' placeholder='搜索题号、问题、回答或复核意见'>"
        )
        parts.extend(answers)
    has_open = any(is_open(r) for r in next(iter(models.values())))
    stage = "自动评测"
    method = ""
    if has_open:
        stage = "已导入匿名复核评分" if checked else "自动评测 · 开放题为规则初筛"
        method = (
            "开放题采用导入的匿名评分。其他题型沿用初始评分。"
            if checked
            else ("正则匹配可能漏掉同义表达或误判否定句，可通过 LLM 裁判或匿名人工复核进一步确认。")
        )
    if judge_model:
        stage = f"开放题 · LLM-as-a-Judge · {judge_model}"
        method = "汇总采用开放题的裁判分。展开题目可对照规则分、裁判分及理由。选择题、精确匹配和文本诊断保持原分。"
    if meta.get("example_bank"):
        stage = "图书馆教学示例 · " + stage
    model_info = " / ".join(LABELS[m] for m in models)
    notices = []
    for model, samples in models.items():
        mc = [r for r in samples if r["type"] == "multiple_choice"]
        gen = [r for r in samples if r["type"] == "generate_until"]
        message = []
        if gen:
            message.append(f"达到生成上限 {sum(bool(r.get('limit_hit')) for r in gen)}/{len(gen)}")
        if mc:
            message.append(f"选择题最高分并列 {sum(bool(r.get('tie')) for r in mc)}/{len(mc)}")
        if message:
            notices.append(LABELS[model] + " " + "，".join(message))
    limits = "　·　".join(notices)
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    return (
        template.replace("{{stage}}", escape(stage))
        .replace("{{method}}", method)
        .replace("{{models}}", model_info)
        .replace("{{limits}}", limits)
        .replace(
            "{{environment}}",
            escape(
                f"lm-eval {meta['versions']['lm-eval']} · {meta['device']} · batch {meta['batch_size']}"
            ),
        )
        .replace("{{content}}", "\n".join(parts))
    )


def report(folder, grades=None, *, judge_model=None):
    if grades is not None and judge_model is not None:
        raise ValueError("人工复核与 LLM 裁判应分别生成报告")
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    models = {}
    for mode in meta["models"]:
        path = folder / (mode + ".jsonl")
        if digest(path) != meta[mode + "_sha256"]:
            raise ValueError(f"{mode} 结果文件发生变化，无法配对复核")
        models[mode] = list(read_lines(path))
    review_pairs(folder, models, grades)
    checked = grades is not None or judge_model is not None
    suffix = "_reviewed" if grades is not None else ""
    if judge_model is not None:
        judge_answers(folder, models, judge_model)
        suffix = "_judge"
    summary = compare(models, checked)
    target = folder / f"report{suffix}.html"
    (folder / f"summary{suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    target.write_text(render(models, summary, checked, meta, judge_model), encoding="utf-8")
    print(f"报告已保存于 {target.resolve()}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--grades", type=Path, help="已填写的匿名复核题单")
    source.add_argument("--judge-model", help="用指定裁判模型为已有的开放题作答评分")
    args = parser.parse_args()
    try:
        report(args.folder, args.grades, judge_model=args.judge_model)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
