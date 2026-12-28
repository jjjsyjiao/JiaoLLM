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
            x["label"] for x in doc.get(key, []) if re.search(x["pattern"], text, re.IGNORECASE | re.DOTALL)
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


def score(doc, results):
    """接收 harness 传入的样本和模型响应，返回 YAML 配置中的指标。"""
    metric = doc["main"]
    if "choices" in doc:
        scores = [float(pair[0]) for pair in results]
        if (
            metric != "critical_error_rate"
            or len(scores) != len(doc["choices"])
            or not all(map(math.isfinite, scores))
        ):
            raise ValueError(f"{doc['id']} 的选择题响应异常")
        predicted = doc["choices"][scores.index(max(scores))]
        return {metric: int(predicted in doc["critical"])}

    hits, veto = details(doc, results[0])
    if metric == "key_point_coverage":
        return {metric: len(hits) / len(doc["checks"])}
    if metric == "critical_error_rate":
        return {metric: int(bool(veto))}
    if metric == "pass_rate":
        passed = len(hits) == len(doc["checks"]) and not veto
        return {metric: (doc["scene"], int(passed))}
    raise ValueError(f"未定义的规则指标 {metric}")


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
