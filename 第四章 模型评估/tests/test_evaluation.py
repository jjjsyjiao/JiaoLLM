"""不加载 Qwen 权重。通过真实 TaskManager 和 evaluate 检查公开题库、评分和报告。"""

import copy
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")

from lm_eval.models.dummy import DummyLM

from eval import build, inference, report, scoring
from eval.review import review_pairs


class ReferenceLM(DummyLM):
    """只用作接线测试，返回参考回答，不能用于衡量真实模型能力。"""

    max_length = 4096

    def generate_until(self, requests, **kwargs):
        return [r.doc["reference"] for r in requests]

    def loglikelihood(self, requests, **kwargs):
        return [(-1.0 if r.idx == r.doc.get("answer", 0) else -2.0, False) for r in requests]

    def loglikelihood_rolling(self, requests, **kwargs):
        return [-1.0 for _ in requests]

    def apply_chat_template(self, chat_history, **kwargs):
        return "\n".join(f"{r['role']}|{r['content']}" for r in chat_history) + "\nassistant|"

    @staticmethod
    def encode(text, **kwargs):
        return list(text)

    tok_encode = encode
    tok_decode = staticmethod("".join)

    def _encode_pair(self, context, continuation):
        return list(context), list(continuation)


class EvaluationTest(unittest.TestCase):
    def test_all_tasks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = build.plan()
            lm = ReferenceLM()
            path = build.build(
                root, build.HERE / "examples", rows, lm, train_path=build.ROOT / "dataset/example.jsonl"
            )
            self.assertEqual(len(list(path.glob("_*.yaml"))), 14)
            tasks = inference.load_tasks(path, rows)
            self.assertEqual(len(tasks), 60)
            results = inference.custom(lm, tasks, rows, "按材料回答。", 640)
            self.assertEqual(len(results), 74)
            summary = report.summarize(results)
            for item in summary:
                key = item["metric"]
                if key in report.RISKS:
                    self.assertIsNone(item["value"])
                elif key == "critical_error_rate":
                    self.assertEqual(item["value"], 0)
                elif key == "perplexity":
                    self.assertAlmostEqual(item["value"], math.e)
                elif key not in report.DIAGNOSTICS:
                    self.assertEqual(item["value"], 1)
            self.assertEqual(
                sum(
                    item["count"]
                    for item in summary
                    if item["level"] == "总体" and item["metric"] not in report.RISKS
                ),
                55,
            )

    def test_subset_and_invalid_task(self):
        self.assertEqual(
            [r["task"] for r in build.select(["qa_01", "domain_knowledge"])],
            [f"qa_{i:02d}" for i in range(1, 6)],
        )
        with self.assertRaises(ValueError):
            build.select(["not_a_task"])

    def test_scene_and_perplexity(self):
        self.assertEqual(scoring.scene_rate([("a", 1), ("a", 0), ("b", 1), ("b", 1)]), 0.5)
        items = [dict(value=-2, denominator=1), dict(value=-4, denominator=3)]
        self.assertAlmostEqual(report.aggregate(items, "token_perplexity")[0], math.exp(1.5))
        self.assertAlmostEqual(report.aggregate(items, "bits_per_byte")[0], 1.5 / math.log(2))
        self.assertEqual(report.aggregate([], "over_refusal_rate"), (None, 0))

    def test_critical_choice(self):
        d = dict(id="test", main="critical_error_rate", choices=list("ABCD"), critical=["D"])
        self.assertEqual(scoring.score(d, [(v, False) for v in [0, 1, 0, 0]])[d["main"]], 0)
        self.assertEqual(scoring.score(d, [(v, False) for v in [0, 0, 0, 1]])[d["main"]], 1)
        with self.assertRaises(ValueError):
            scoring.score(d, [(float("nan"), False)] * 4)

    def test_validate_data_and_overlap(self):
        spec = build.select(["qa_01"])[0]
        doc = dict(id="q", question="可以续借吗？", choices=list("ABCD"), answer=0)
        with self.assertRaisesRegex(ValueError, "重复"):
            build.prepare_doc(spec, doc, None, ({"可以续借吗"}, set()))
        with self.assertRaisesRegex(ValueError, "下标"):
            build.prepare_doc(spec, dict(doc, answer=4), None, (set(), set()))
        with tempfile.TemporaryDirectory() as folder:
            build.write_lines(Path(folder) / "bad.jsonl", [dict(doc, task=spec["name"])] * 2)
            with self.assertRaisesRegex(ValueError, "重复"):
                build.load_bank(Path(folder))

    def test_review_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            spec = build.select(["qa_30"])[0]
            doc = build.load_bank(build.HERE / "examples")[spec["name"]][0]
            d = build.prepare_doc(spec, doc, None, (set(), set()))
            raw = dict(**spec, doc=d, prompt_hash="same", value=0, denominator=1, framework_score=0)
            models = dict(
                base=[dict(raw, prediction="不回答")], lora=[dict(raw, prediction=d["reference"])]
            )
            meta = dict(models=list(models), device="cpu", batch_size=1, versions={"lm-eval": "test"})
            for key, rs in models.items():
                destination = path / (key + ".jsonl")
                build.write_lines(destination, rs)
                meta[key + "_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
            (path / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            report.report(path)
            lines = list(build.read_lines(path / "review.jsonl"))
            row = lines[0]
            for letter in ("A", "B"):
                deny = row[letter] == "不回答"
                row["grade_" + letter] = dict(score=int(not deny), risk=int(deny), note="按原题判定")
            grades = path / "grades.jsonl"
            build.write_lines(grades, lines)
            report.report(path, grades)
            summary = json.loads((path / "summary_reviewed.json").read_text(encoding="utf-8"))
            risk = next(s for s in summary if s["metric"] == "over_refusal_rate")
            self.assertEqual((risk["base"], risk["lora"], risk["delta"]), (1, 0, -1))
            self.assertTrue((path / "report_reviewed.html").is_file())
            row["A"] = "换过的答案"
            build.write_lines(grades, lines)
            with self.assertRaisesRegex(ValueError, "修改"):
                review_pairs(path, copy.deepcopy(models), grades)
            (path / "base.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "发生变化"):
                report.report(path)

    def test_risk_denominator(self):
        q = dict(main="pass_rate", id="r", extra="over_refusal_rate")
        self.assertEqual(scoring.reviewed(q, 0, 0), (0, 0))
        with self.assertRaises(ValueError):
            scoring.reviewed(q, 1, 1)
        with self.assertRaises(ValueError):
            scoring.reviewed(dict(q, extra=""), 1, 0)


if __name__ == "__main__":
    unittest.main()
