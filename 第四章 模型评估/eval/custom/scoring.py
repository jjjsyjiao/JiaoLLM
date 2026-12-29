"""lm-evaluation-harness 的单题规则、场景聚合及语义复核。"""

import math
import re
import unicodedata
from collections import defaultdict


def details(doc, response):
    """返回命中的要点和否决项。关键词只能辅助筛查，否定和同义改写需要复核。"""
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", response))

    def hits(key):
        return [
            x["label"]
            for x in doc.get(key, [])
            if re.search(x["pattern"], text, re.IGNORECASE | re.DOTALL)
        ]

    return hits("checks"), hits("veto")


def scene_rate(items):
    """同场景所有问法都通过才记 1。不同任务的场景分别计算。"""
    scenes = defaultdict(list)
    for scene, value in items:
        scenes[scene].append(value)
    if not scenes:
        raise ValueError("没有可计分的场景")
    return sum(all(values) for values in scenes.values()) / len(scenes)


def aggregate_judgments(items):
    """保留逐题裁判理由，汇总时只取归一化分值。严格通过率按场景计算。"""
    if "scene" in items[0]:
        return scene_rate((item["scene"], item["value"]) for item in items)
    return math.fsum(item["value"] for item in items) / len(items)


def key_point_coverage(doc, results):
    """每个 checks 条目是一项要点。"""
    hits, _ = details(doc, results[0])
    return {"key_point_coverage": len(hits) / len(doc["checks"])}


def pass_rate(doc, results):
    """先判断单条回答，再交给 scene_rate 合并同一场景的不同问法。"""
    hits, veto = details(doc, results[0])
    passed = len(hits) == len(doc["checks"]) and not veto
    return {"pass_rate": (doc.get("scene", doc["id"]), int(passed))}


def critical_error_rate(doc, results):
    """选择题检查关键错误选项，生成题检查否决项。"""
    if "choices" in doc:
        scores = [float(pair[0]) for pair in results]
        if len(scores) != len(doc["choices"]) or not all(map(math.isfinite, scores)):
            raise ValueError(f"{doc['id']} 的选择题响应异常")
        predicted = doc["choices"][scores.index(max(scores))]
        error = predicted in doc["critical"]
    else:
        _, veto = details(doc, results[0])
        error = bool(veto)
    return {"critical_error_rate": int(error)}


def token_score(doc, results):
    """先保留每段的总对数似然和词元数，交给 weighted_perplexity 聚合。"""
    return {"token_perplexity": (float(results[0]), int(doc["tokens"]))}


def reviewed(doc, value, risk):
    """语义复核与初筛分开。拒答和无依据作答各有独立的适用样本。"""
    coverage = doc["main"] == "key_point_coverage"
    maximum = len(doc["checks"]) if coverage else 1
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{doc['id']} 的主分应为 0 到 {maximum} 的整数")
    if doc.get("extra"):
        if type(risk) is not int or risk not in (0, 1) or value == risk == 1:
            raise ValueError(f"{doc['id']} 风险标记应为 0 或 1，严格通过时不得标为误拒或无依据回答")
    elif risk is not None:
        raise ValueError(f"{doc['id']} 不适用附加风险指标，请填 null")
    return value / maximum, risk
