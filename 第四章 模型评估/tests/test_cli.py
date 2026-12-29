"""用本地微型模型走通原生命令行，验证两种输入口径和输出。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "eval/cli/run.sh"


def tiny_model(folder):
    """按字符切分，所有 logits 相同，贪心生成第一步即结束。"""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = ["[EOS]", "[PAD]", "[UNK]", "A", "B", "C", "D"]
    backend = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="[EOS]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        chat_template="{% for m in messages %}{{ m.role }}|{{ m.content }}{% endfor %}assistant|",
    )
    tokenizer.save_pretrained(folder)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_layer=1,
            n_head=1,
            n_embd=8,
            eos_token_id=0,
            pad_token_id=1,
            bos_token_id=0,
        )
    )
    model.lm_head.weight.detach().zero_()
    model.save_pretrained(folder)


class CLITest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "评估 结果"
        self.model = self.folder / "测试 模型"

    def execute(self, command, cwd):
        env = dict(
            os.environ,
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            HF_HOME=str(self.folder / "hf"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            MODEL_DIR=str(self.model),
            ADAPTER_DIR=str(self.folder / "missing"),
            OUT_DIR=str(self.out),
            DEVICE="cpu",
        )
        return subprocess.run(
            command,
            check=False,
            env=env,
            cwd=cwd,
            timeout=180,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    def invoke(self, *args):
        return self.execute(["bash", str(RUN), *args], self.folder)

    def evaluate(self, *args):
        tiny_model(self.model)
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stdout[-2500:])
        path = self.out / "results"
        (summary,) = path.rglob("results_*.json")
        return json.loads(summary.read_text(encoding="utf-8"))["results"]

    def sample(self, task):
        (path,) = (self.out / "results").rglob(f"samples_{task}_*.jsonl")
        return json.loads(path.read_text(encoding="utf-8").splitlines()[0])

    def test_standalone_yaml_works_without_a_build_step(self):
        tiny_model(self.model)
        result = self.execute(
            [
                "lm_eval",
                "--model",
                "hf",
                "--model_args",
                f"pretrained={self.model}",
                "dtype=float32",
                "--tasks",
                "library_mcq",
                "--include_path",
                "eval/cli/tasks",
                "--apply_chat_template",
                "--device",
                "cpu",
                "--batch_size",
                "1",
                "--log_samples",
                "--output_path",
                str(self.out),
            ],
            ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-2500:])
        (summary,) = self.out.rglob("results_*.json")
        (samples,) = self.out.rglob("samples_library_mcq_*.jsonl")
        scores = json.loads(summary.read_text(encoding="utf-8"))["results"]["library_mcq"]

        def read(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        questions = read(ROOT / "eval/examples/choice.jsonl")
        records = read(samples)
        self.assertEqual([row["doc"]["id"] for row in records], [q["id"] for q in questions])
        # 微型模型每个选项得分相同，框架按第一个候选 A 判分。
        self.assertAlmostEqual(
            scores["acc,none"], sum(q["answer"] == 0 for q in questions) / len(questions)
        )

    def test_default_qa_uses_public_system_and_custom_scoring(self):
        scores = self.evaluate()
        self.assertEqual(set(scores), {"qa_01", "qa_30"})
        self.assertIn("acc,none", scores["qa_01"])
        self.assertEqual(scores["qa_30"]["pass_rate,none"], 0)
        args = self.sample("qa_01")["arguments"]
        self.assertEqual([v["arg_1"] for v in args.values()], list("ABCD"))
        prompt = self.sample("qa_30")["arguments"]["gen_args_0"]["arg_0"]
        self.assertIn("system|你是青禾图书馆助手", prompt)
        self.assertNotIn("首次可借 21 天。", prompt)

    def test_text_has_no_chat_template(self):
        scores = self.evaluate("base", "text")
        self.assertEqual(set(scores), {"qa_05", "qa_26", "qa_27", "qa_28", "qa_29"})
        self.assertIn("token_perplexity,none", scores["qa_28"])
        for name in ("qa_05", "qa_28"):
            sample = self.sample(name)
            args = sample["arguments"]["gen_args_0"]
            doc = sample["doc"]
            expected = [doc["text"]] if name == "qa_28" else [doc["question"], doc["continuation"]]
            self.assertEqual(list(args.values()), expected)

    def test_invalid_inputs_do_not_start_a_run(self):
        for args in (("bad",), ("base", "unknown"), ("base", "qa", "extra")):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args).returncode, 2)
        self.assertFalse(self.out.exists())

    def test_missing_adapter_never_falls_back_to_base(self):
        self.model.mkdir()
        result = self.invoke("lora")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("adapter", result.stdout)
        self.assertFalse(self.out.exists())

    def test_model_dir_must_point_to_the_base_model(self):
        result = self.invoke("base")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MODEL_DIR", result.stdout)
        tiny_model(self.model)
        (self.model / "adapter_config.json").write_text("{}", encoding="utf-8")
        result = self.invoke("base")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ADAPTER_DIR", result.stdout)
        self.assertFalse(self.out.exists())

    def test_existing_results_are_preserved(self):
        tiny_model(self.model)
        self.out.mkdir()
        marker = self.out / "original"
        marker.write_text("keep", encoding="utf-8")
        self.assertNotEqual(self.invoke("base").returncode, 0)
        self.assertEqual(list(self.out.iterdir()), [marker])
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
