"""用本地微型模型走通原生命令行，验证两种输入口径和输出。"""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = ROOT / "eval/custom"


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
    def test_cli_examples_use_both_qwen_stop_tokens(self):
        def commands(path):
            text = path.read_text(encoding="utf-8")
            blocks = re.findall(r"```bash\n(lm_eval .*?)\n```", text, flags=re.DOTALL)
            return [shlex.split(block.replace("\\\n", " ")) for block in blocks]

        quick = commands(ROOT / "README.md")
        all_commands = commands(CUSTOM / "README.md")
        self.assertEqual(len(quick), 2)
        self.assertEqual(quick, all_commands[:2])
        self.assertEqual(len(all_commands), 6)
        for args in all_commands:
            if "ch4_text" in args:
                self.assertNotIn("--apply_chat_template", args)
                self.assertNotIn("--gen_kwargs", args)
            else:
                self.assertIn("--apply_chat_template", args)
                self.assertIn("--gen_kwargs", args)
                self.assertEqual(args[args.index("--gen_kwargs") + 1], "eos_token_id=[248046,248044]")

    def test_static_tasks_are_ready_in_checkout(self):
        self.assertEqual(len(list(CUSTOM.glob("qa_*.yaml"))), 60)
        self.assertEqual(len(list(CUSTOM.glob("_*.yaml"))), 14)
        self.assertTrue((CUSTOM / "scoring.py").is_file())
        self.assertFalse((ROOT / "eval/build.py").exists())
        self.assertFalse((ROOT / "eval/cli/run.sh").exists())
        datasets = sorted(CUSTOM.glob("*.jsonl"))
        docs = [
            json.loads(line) for p in datasets for line in p.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(docs), 68)
        self.assertEqual(len({d["id"] for d in docs}), 68)
        self.assertEqual(len(datasets), 58)

    def evaluate(self, tag, chat):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        model = folder / "测试 模型"
        out = folder / "评估 结果"
        tiny_model(model)
        command = [
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model}",
            "dtype=float32",
            "--tasks",
            tag,
            "--include_path",
            "eval/custom",
            "--device",
            "cpu",
            "--batch_size",
            "1",
            "--num_fewshot",
            "0",
            "--seed",
            "42",
            "--log_samples",
            "--output_path",
            str(out),
        ]
        if chat:
            command.extend(["--apply_chat_template", "--system_instruction", "你是青禾图书馆助手。"])
            # 使用这个微型分词器的 编号，验证命令行能把两个结束符传到生成请求。
            command.extend(["--gen_kwargs", "eos_token_id=[0,1]"])
        env = dict(
            os.environ,
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            HF_HOME=str(folder / "hf"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
        )
        proc = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            timeout=240,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-2500:])
        (summary,) = out.rglob("results_*.json")
        scores = json.loads(summary.read_text(encoding="utf-8"))["results"]
        logs = {}
        for task in scores:
            (path,) = out.rglob(f"samples_{task}_*.jsonl")
            logs[task] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return scores, logs

    def test_native_qa_uses_chat_and_custom_scoring(self):
        scores, logs = self.evaluate("ch4_qa", True)
        self.assertEqual(len(scores), 55)
        self.assertEqual(sum(map(len, logs.values())), 61)
        self.assertIn("acc,none", scores["qa_01"])
        self.assertEqual(scores["qa_30"]["pass_rate,none"], 0)
        self.assertEqual(scores["qa_46"]["critical_error_rate,none"], 1)
        args = logs["qa_01"][0]["arguments"]
        self.assertEqual([v["arg_1"] for v in args.values()], list("ABCD"))
        request = logs["qa_30"][0]["arguments"]["gen_args_0"]
        self.assertEqual(request["arg_1"].get("eos_token_id"), [0, 1])
        prompt = request["arg_0"]
        self.assertIn("system|你是青禾图书馆助手", prompt)
        self.assertNotIn("首次可借 21 天。", prompt)

    def test_native_text_has_no_chat_template(self):
        scores, logs = self.evaluate("ch4_text", False)
        self.assertEqual(set(scores), {"qa_05", "qa_26", "qa_27", "qa_28", "qa_29"})
        self.assertEqual(sum(map(len, logs.values())), 13)
        self.assertIn("token_perplexity,none", scores["qa_28"])
        for name, samples in logs.items():
            for sample in samples:
                args = sample["arguments"]["gen_args_0"]
                doc = sample["doc"]
                expected = (
                    [doc["question"], doc["continuation"]]
                    if name in ("qa_05", "qa_29")
                    else [doc["text"]]
                )
                self.assertEqual(list(args.values()), expected)
