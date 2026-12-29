"""不加载 Qwen 权重。通过真实 TaskManager 和 evaluate 检查公开题库、评分和报告。"""

import copy
import csv
import hashlib
import json
import math
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock, patch

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")

from lm_eval.models.dummy import DummyLM
from lm_eval.tasks import TaskManager

from eval import checks, files, inference, report, run
from eval.custom import scoring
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

    passage_lengths: ClassVar = {
        r["text"]: r["tokens"] for r in files.read_lines(files.CUSTOM / "passages.jsonl")
    }

    @classmethod
    def encode(cls, text, **kwargs):
        # 用固定长度模拟 Qwen 对三条留出段落的分词，真实分词由本地模型另行校验。
        return list(text)[: cls.passage_lengths.get(text, len(text))]

    tok_encode = encode
    tok_decode = staticmethod("".join)

    def _encode_pair(self, context, continuation):
        return list(context), list(continuation)


class EvaluationTest(unittest.TestCase):
    def test_index_groups_and_data_files_match(self):
        manager = TaskManager(include_path=str(files.CUSTOM), include_defaults=False)
        self.assertEqual(len(manager.all_groups), 14)
        self.assertEqual(set(manager.all_tags), {"ch4_qa", "ch4_text"})
        with (files.CUSTOM / "blueprint.csv").open(encoding="utf-8-sig") as f:
            catalog = list(csv.DictReader(f))
        self.assertEqual(len(catalog), 60)
        with chdir(files.ROOT):
            loaded = manager.load(["domain_capability", "business_reliability"])
        groups = loaded["group_map"]
        tasks = loaded["tasks"]
        self.assertEqual(set(tasks), {entry["任务名"] for entry in catalog})
        for entry in catalog:
            name = entry["任务名"]
            task = tasks[name]
            self.assertIn(name, groups[entry["分组名"]])
            self.assertIn(entry["分组名"], groups[entry["基准名"]])
            self.assertEqual(
                task.get_config("dataset_kwargs")["data_files"]["test"],
                "eval/custom/" + entry["数据文件"],
            )
            self.assertEqual(task.OUTPUT_TYPE, entry["任务类型"])
            (metric,) = task.get_config("metric_list")
            self.assertEqual(metric["metric"], entry["主指标标识"])
            self.assertEqual(metric["higher_is_better"], entry["主指标方向"] == "↑")
            meta = task.get_config("metadata")
            self.assertEqual(meta["label"], entry["子任务"])
            self.assertEqual(meta["section"], entry["基准"])
            self.assertEqual(meta["group_name"], entry["分组"])
            self.assertEqual(meta.get("review_metric", ""), entry["风险指标标识"])

    def test_code_entry_writes_paired_report_without_cli_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ("model.safetensors", "adapter_config.json", "adapter_model.safetensors"):
                (root / filename).write_bytes(b"test")
            config = run.Config(
                out=root / "pair",
                tasks=("qa_01", "qa_30"),
                model_dir=root,
                adapter_dir=root,
                device="cpu",
                batch_size=1,
            )
            with (
                patch("utils.lora_utils.load_tokenizer", return_value=Mock(chat_template="offline")),
                patch("eval.inference.load_lm", side_effect=[ReferenceLM(), ReferenceLM()]) as load,
            ):
                report_path = run.evaluate_models(config)
            self.assertEqual([call.args[2] for call in load.call_args_list], ["base", "lora"])
            self.assertEqual(report_path, config.out / "report.html")
            self.assertTrue(report_path.is_file())
            for name in ("base", "lora"):
                rows = list(files.read_lines(config.out / (name + ".jsonl")))
                self.assertEqual([r["task"] for r in rows], ["qa_01", "qa_30"])
            self.assertTrue((config.out / "review.jsonl").exists())
            meta = json.loads((config.out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["inputs"]["qa_30"], files.digest(files.CUSTOM / "qa_30.jsonl"))
            summary = json.loads((config.out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(any(row["metric"] == "pass_rate" and row["delta"] == 0 for row in summary))

    def test_passage_requires_correct_qwen_token_count(self):
        spec = {"type": "loglikelihood_rolling", "key": "token_perplexity", "task": "qa_28"}
        doc = next(files.read_lines(files.CUSTOM / "passages.jsonl"))
        with self.assertRaisesRegex(ValueError, "tokens"):
            checks.validate_doc(spec, dict(doc, tokens=1), ReferenceLM(), (set(), set()))

    def test_all_tasks(self):
        lm = ReferenceLM()
        names = ["domain_capability", "business_reliability"]
        tasks = inference.load_tasks(names)
        rows = inference.task_rows(tasks)
        self.assertEqual(len(tasks), 60)
        self.assertEqual(len({r["group_name"] for r in rows}), 12)
        checks.check_data(tasks, rows, lm, files.ROOT / "dataset/example.jsonl")
        results = inference.custom(lm, tasks, rows, "按材料回答。")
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
            sorted(inference.load_tasks(["qa_01", "domain_knowledge"])),
            [f"qa_{i:02d}" for i in range(1, 6)],
        )
        with self.assertRaisesRegex(ValueError, "未知"):
            inference.load_tasks(["unknown_task"])

    def test_python_api_uses_same_static_files_from_another_directory(self):

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            tasks = inference.load_tasks(["qa_01", "qa_30"], max_new_tokens=80)
            self.assertEqual(set(tasks), {"qa_01", "qa_30"})
            self.assertEqual(tasks["qa_30"].get_config("generation_kwargs")["max_gen_toks"], 80)
            for name, task in tasks.items():
                self.assertEqual(
                    list(task.test_docs()), list(files.read_lines(files.CUSTOM / (name + ".jsonl")))
                )
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertEqual(
            inference.load_tasks(["qa_30"])["qa_30"].get_config("generation_kwargs")["max_gen_toks"], 640
        )

    def test_api_keeps_previous_experiments(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            previous = out / "report.html"
            previous.write_text("previous", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "空目录"):
                run.evaluate_models(run.Config(out=out, tasks=["qa_01"]))
            self.assertEqual(previous.read_text(encoding="utf-8"), "previous")

    def test_api_requires_requested_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(FileNotFoundError, "adapter"):
                run.evaluate_models(
                    run.Config(out=path / "result", model="both", adapter_dir=path / "missing")
                )
            self.assertFalse((path / "result").exists())

    def test_scene_and_perplexity(self):
        self.assertEqual(scoring.scene_rate([("a", 1), ("a", 0), ("b", 1), ("b", 1)]), 0.5)
        items = [dict(value=-2, denominator=1), dict(value=-4, denominator=3)]
        self.assertAlmostEqual(report.aggregate(items, "token_perplexity")[0], math.exp(1.5))
        self.assertAlmostEqual(report.aggregate(items, "bits_per_byte")[0], 1.5 / math.log(2))
        self.assertEqual(report.aggregate([], "over_refusal_rate"), (None, 0))

    def test_critical_choice(self):
        d = dict(id="test", main="critical_error_rate", choices=list("ABCD"), critical=["D"])
        self.assertEqual(
            scoring.critical_error_rate(d, [(v, False) for v in [0, 1, 0, 0]])[d["main"]], 0
        )
        self.assertEqual(
            scoring.critical_error_rate(d, [(v, False) for v in [0, 0, 0, 1]])[d["main"]], 1
        )
        with self.assertRaises(ValueError):
            scoring.critical_error_rate(d, [(float("nan"), False)] * 4)

    def test_validate_data_and_overlap(self):
        tasks = inference.load_tasks(["qa_01"])
        spec = inference.task_rows(tasks)[0]
        doc = dict(id="q", question="可以续借吗？", choices=list("ABCD"), answer=0)
        with self.assertRaisesRegex(ValueError, "重复"):
            checks.validate_doc(spec, doc, None, ({"可以续借吗"}, set()))
        with self.assertRaisesRegex(ValueError, "下标"):
            checks.validate_doc(spec, dict(doc, answer=4), None, (set(), set()))

        duplicate = Mock()
        duplicate.test_docs.return_value = [doc, doc]
        with self.assertRaisesRegex(ValueError, "重复"):
            checks.check_data({"qa_01": duplicate}, [spec], None)

    def test_review_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            tasks = inference.load_tasks(["qa_30"])
            spec = inference.task_rows(tasks)[0]
            doc = next(iter(tasks["qa_30"].test_docs()))
            d = dict(doc, main=spec["key"], extra=spec["extra"], scene=doc["id"])
            raw = dict(**spec, doc=d, prompt_hash="same", value=0, denominator=1, framework_score=0)
            models = dict(
                base=[dict(raw, prediction="不回答")], lora=[dict(raw, prediction=d["reference"])]
            )
            meta = dict(models=list(models), device="cpu", batch_size=1, versions={"lm-eval": "test"})
            for key, rs in models.items():
                destination = path / (key + ".jsonl")
                files.write_lines(destination, rs)
                meta[key + "_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
            (path / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            report.report(path)
            lines = list(files.read_lines(path / "review.jsonl"))
            row = lines[0]
            for letter in ("A", "B"):
                deny = row[letter] == "不回答"
                row["grade_" + letter] = dict(score=int(not deny), risk=int(deny), note="按原题判定")
            grades = path / "grades.jsonl"
            files.write_lines(grades, lines)
            report.report(path, grades)
            summary = json.loads((path / "summary_reviewed.json").read_text(encoding="utf-8"))
            risk = next(s for s in summary if s["metric"] == "over_refusal_rate")
            self.assertEqual((risk["base"], risk["lora"], risk["delta"]), (1, 0, -1))
            self.assertTrue((path / "report_reviewed.html").is_file())
            row["A"] = "换过的答案"
            files.write_lines(grades, lines)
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
