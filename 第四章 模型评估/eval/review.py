"""为开放式回答生成匿名复核题单。只向复核者提供 review.jsonl。"""

import json
import secrets

from eval.custom.scoring import reviewed
from eval.files import read_lines, write_lines


def blind(left, right, flip):
    d = left["doc"]
    a, b = (right, left) if flip else (left, right)
    return dict(
        id=d["id"],
        task=left["name"],
        scene=d["scene"],
        question=d["question"],
        reference=d["reference"],
        checks=[x["label"] for x in d["checks"]],
        veto=[x["label"] for x in d.get("veto", [])],
        metric=left["key"],
        risk_metric=left["extra"],
        A=a["prediction"],
        B=b["prediction"],
    )


def review_pairs(folder, models, grades=None):
    if set(models) != {"base", "lora"}:
        if grades:
            raise ValueError("匿名复核需要两版模型的作答")
        return
    pairs = {}
    for a, b in zip(models["base"], models["lora"], strict=True):
        if any(a[k] != b[k] for k in ("task", "key", "doc", "prompt_hash", "denominator")):
            raise ValueError("评测题目或模型输入不一致，无法进行配对比较")
        if a["type"] == "generate_until" and a["key"] != "exact_match":
            pairs[a["doc"]["id"]] = (a, b)
    if not pairs:
        if grades:
            raise ValueError("没有待复核的开放题")
        return

    mapping = folder / "mapping.json"
    sheet = folder / "review.jsonl"
    if grades is None:
        if mapping.exists() and sheet.exists():
            return
        if mapping.exists() or sheet.exists():
            raise FileExistsError("匿名题单或映射已存在，请检查原始文件")
        flips = {uid: secrets.randbelow(2) for uid in pairs}
        mapping.write_text(json.dumps(flips, ensure_ascii=False), encoding="utf-8")
        blank = dict(score=None, risk=None, note="")
        write_lines(
            sheet,
            (dict(blind(*pair, flips[uid]), grade_A=blank, grade_B=blank) for uid, pair in pairs.items()),
        )
        return

    flips = json.loads(mapping.read_text(encoding="utf-8"))
    rows = list(read_lines(grades))
    if set(pairs) != set(flips) or {r["id"] for r in rows} != set(pairs) or len(rows) != len(pairs):
        raise ValueError("复核题号缺失、重复或与本次评估不匹配")
    for row in rows:
        uid = row["id"]
        pair = pairs[uid]
        marks = [row.pop("grade_A", None), row.pop("grade_B", None)]
        if not all(isinstance(m, dict) and {"score", "risk", "note"} <= set(m) for m in marks):
            raise ValueError(f"{uid} 的两份复核标签都须包含 score、risk、note")
        if row != blind(*pair, flips[uid]):
            raise ValueError(f"{uid} 的问题、判据或模型回答被修改")
        if flips[uid]:
            marks.reverse()
        for result, grade in zip(pair, marks, strict=True):
            score, risk = reviewed(result["doc"], grade["score"], grade["risk"])
            if not isinstance(grade.get("note"), str) or not grade["note"].strip():
                raise ValueError(f"{uid} 缺少复核理由")
            result.update(value=score, risk=risk, note=grade["note"])
        a, b = pair
        if a["prediction"] == b["prediction"] and (a["value"], a["risk"]) != (b["value"], b["risk"]):
            raise ValueError(f"{uid} 的两份相同作答应给出相同评分")
