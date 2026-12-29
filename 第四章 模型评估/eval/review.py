"""开放题的两条独立路径。LLM 逐条判分，人工复核者只接收匿名题单。"""

import hashlib
import json
import secrets

from eval.custom.scoring import reviewed
from eval.files import read_lines, write_lines


def is_open(row):
    return row["type"] == "generate_until" and row["key"] != "exact_match"


def judge_answers(folder, models, judge_model):
    """只改动本轮报告内存中的分数。每个有效结果立即落盘，失败后可以继续。"""
    from eval.custom.judge import PROMPT_VERSION, Judge

    items = [(mode, row) for mode, rows in models.items() for row in rows if is_open(row)]
    if not items:
        raise ValueError("所选任务没有需要语义评判的开放题")
    judge = Judge(judge_model, reviewed)
    path = folder / "judge.jsonl"
    saved = list(read_lines(path)) if path.exists() else []
    if len(saved) > len(items):
        raise ValueError("已有裁判记录与本次实验的题数不符")
    seen = {}
    with path.open("a", encoding="utf-8") as log:
        for index, (mode, row) in enumerate(items):
            doc = row["doc"]
            messages = judge.messages(doc, row["prediction"])
            # 摘要包括服务地址和完整提示，排除凭据及被测模型身份。
            request = json.dumps([judge.endpoint, judge.model, messages], ensure_ascii=False)
            fingerprint = hashlib.sha256(request.encode()).hexdigest()
            identity = dict(
                model=mode,
                task=row["task"],
                id=doc["id"],
                metric=row["key"],
                risk_metric=row["extra"] or None,
                judge_model=judge.model,
                prompt_version=PROMPT_VERSION,
                request_sha256=fingerprint,
            )
            key = (row["task"], doc["id"], fingerprint)
            if index < len(saved):
                previous = saved[index]
                if any(previous.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"{doc['id']} 裁判模型或输入与已有记录不符，请另用实验目录")
                grade = judge.check_grade(doc, {k: previous.get(k) for k in ("score", "risk", "note")})
                if previous != {**identity, **grade}:
                    raise ValueError(f"{doc['id']} 已保存的裁判分数与评分字段不一致")
            else:
                grade = seen.get(key)
                if grade is None:
                    grade = judge.grade(doc, row["prediction"])
                entry = json.dumps({**identity, **grade}, ensure_ascii=False, allow_nan=False)
                print(entry, file=log, flush=True)
            if key in seen and seen[key] != grade:
                raise ValueError(f"{doc['id']} 的两份相同作答应给出相同的裁判评分")
            seen[key] = grade
            row.update(
                rule_value=row["value"], value=grade["value"], risk=grade["risk"], note=grade["note"]
            )
    print(f"裁判已评分 {len(items)} 条作答，覆盖 {len(seen)} 份不同的题目与回答")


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
        if is_open(a):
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
            (
                dict(blind(*pair, flips[uid]), grade_A=blank, grade_B=blank)
                for uid, pair in pairs.items()
            ),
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
