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

from judge_server import judge_server

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = ROOT / "eval/custom"


def readme_commands(path):
    """按输出目录索引文档里的模型调用，跳过 ls、validate 等查询命令。"""
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(lm_eval --model .*?)\n```", text, flags=re.DOTALL)
    commands = {}
    for block in blocks:
        args = shlex.split(block.replace("\\\n", " "))
        directory = args[args.index("--output_path") + 1]
        if directory in commands:
            raise ValueError(f"{path} 的两条命令使用了同一个结果目录 {directory}")
        commands[directory] = args
    return commands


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
    def test_guide_explains_cli_flags_and_nested_arguments(self):
        guide = CUSTOM / "README.md"
        used = set()
        for args in readme_commands(guide).values():
            used.update(arg for arg in args if arg.startswith("--"))
            for flag in ("--model_args", "--gen_kwargs", "--metadata"):
                if flag in args:
                    value = args[args.index(flag) + 1]
                    used.update(re.findall(r"(?:^|,)\s*(\w+)=", value))

        # 从参数表的第一列取名称，避免把命令本身当作解释。
        documented = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", guide.read_text(encoding="utf-8"), re.M))
        self.assertFalse(used - documented, f"CLI 参数表缺少 {sorted(used - documented)}")

    def test_cli_examples_run_both_benchmarks_with_qwen_stop_tokens(self):
        chapter = readme_commands(ROOT / "README.md")
        guide = readme_commands(CUSTOM / "README.md")
        paths = {"out/cli/base", "out/cli/lora"}
        self.assertEqual({p for p, args in chapter.items() if "--include_path" in args}, paths)
        self.assertEqual(
            {p for p, args in guide.items() if "--include_path" in args},
            paths | {"out/cli/judge-base", "out/cli/judge-lora"},
        )
        for mode in ("base", "lora"):
            path = f"out/cli/{mode}"
            self.assertEqual(chapter[path], guide[path])
            args = guide[path]
            self.assertNotIn("--metadata", args)
            # 两种方式只改变裁判开关和输出目录，确保原始模型的推理参数完全相同。
            judged = guide[f"out/cli/judge-{mode}"].copy()
            idx = judged.index("--metadata")
            self.assertEqual(judged[idx + 1], "judge_model=library-judge")
            del judged[idx : idx + 2]
            judged[judged.index("--output_path") + 1] = path
            self.assertEqual(judged, args)
            start = args.index("--tasks") + 1
            stop = next(i for i in range(start, len(args)) if args[i].startswith("--"))
            self.assertEqual(args[start:stop], ["business_reliability", "domain_capability"])
            self.assertEqual(args[args.index("--include_path") + 1], "eval/custom")
            model_args = args[args.index("--model_args") + 1].split(",")
            self.assertEqual("peft=out/adapter" in model_args, mode == "lora")
            self.assertNotIn("--limit", args)
            self.assertIn("--apply_chat_template", args)
            self.assertIn("--system_instruction", args)
            self.assertEqual(args[args.index("--gen_kwargs") + 1], "eos_token_id=[248046,248044]")

    def test_builtin_examples_select_native_tasks_without_business_prompts(self):
        from lm_eval.tasks import TaskManager

        chapter = readme_commands(ROOT / "README.md")
        guide = readme_commands(CUSTOM / "README.md")
        tasks = ["mmlu", "ceval-valid", "xcopa_zh"]
        trial = ["mmlu_abstract_algebra", "ceval-valid_computer_network", "xcopa_zh"]
        names = set(tasks + trial + ["mmlu_stem"])
        self.assertEqual(set(TaskManager().match_tasks(sorted(names))), names)
        for mode in ("base", "lora", "check"):
            path = f"out/cli/general-{mode}"
            self.assertIn(path, guide)
            args = guide[path]
            if mode == "check":
                self.assertEqual(args[args.index("--limit") + 1], "1")
            else:
                self.assertEqual(args, chapter[path])
                self.assertNotIn("--limit", args)
            start = args.index("--tasks") + 1
            stop = next(i for i in range(start, len(args)) if args[i].startswith("--"))
            self.assertEqual(args[start:stop], trial if mode == "check" else tasks)
            self.assertEqual(args[args.index("--num_fewshot") + 1], "0")
            self.assertEqual(args[args.index("--model") + 1], "hf-multimodal")
            model_args = args[args.index("--model_args") + 1].split(",")
            self.assertIn("pretrained=models/Qwen3.5-2B", model_args)
            self.assertEqual("peft=out/adapter" in model_args, mode == "lora")
            self.assertIn("--log_samples", args)
            custom_flags = {
                "--include_path",
                "--system_instruction",
                "--apply_chat_template",
                "--gen_kwargs",
                "--metadata",
            }
            self.assertFalse(custom_flags.intersection(args))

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

    def evaluate(self, *tasks, chat, judge_model=None):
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
            *tasks,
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
            # 使用微型分词器的编号，验证命令行能把两个结束符传到生成请求。
            command.extend(["--gen_kwargs", "eos_token_id=[0,1]"])
        if judge_model:
            command.extend(["--metadata", f"judge_model={judge_model}"])
            # 保证生成一个非空的 A；否则微型模型只生成 EOS，不会请求裁判。
            command[command.index("--gen_kwargs") + 1] += ",max_gen_toks=1,forced_eos_token_id=3"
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
        report = json.loads(summary.read_text(encoding="utf-8"))
        logs = {}
        for task in report["configs"]:
            (path,) = out.rglob(f"samples_{task}_*.jsonl")
            logs[task] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return report, logs

    def test_native_benchmarks_keep_text_plain_and_qa_in_chat(self):
        report, logs = self.evaluate("business_reliability", "domain_capability", chat=True)
        groups = report["group_subtasks"]
        for name, count, inputs in (("business_reliability", 31, 36), ("domain_capability", 29, 38)):
            self.assertEqual(len(groups[name]), 6)
            tasks = [t for group in groups[name] for t in groups[group]]
            self.assertEqual(len(set(tasks)), count)
            self.assertEqual(sum(len(logs[t]) for t in tasks), inputs)
        self.assertEqual(len(logs), 60)
        for name, samples in logs.items():
            kind = report["configs"][name]["output_type"]
            for sample in samples:
                doc = sample["doc"]
                for args in sample["arguments"].values():
                    if kind == "loglikelihood":
                        self.assertEqual(list(args.values()), [doc["question"], doc["continuation"]])
                    elif kind == "loglikelihood_rolling":
                        self.assertEqual(list(args.values()), [doc["text"]])
                    else:
                        self.assertTrue(args["arg_0"].startswith("system|你是青禾图书馆助手。user|"))
                        self.assertTrue(args["arg_0"].endswith("assistant|"))

    def test_native_judge_adds_metrics_only_for_open_answers(self):
        with judge_server() as requests:
            report, logs = self.evaluate(
                "business_reliability", "domain_capability", chat=True, judge_model="library-judge"
            )
        self.assertEqual(len(requests), 53)
        self.assertNotIn("local-test", json.dumps([report, logs]))
        scores = report["results"]
        self.assertEqual(scores["qa_02"]["key_point_coverage,none"], 0)
        self.assertAlmostEqual(scores["qa_02"]["judge_key_point_coverage,none"], 1 / 3)
        self.assertEqual(scores["qa_30"]["judge_pass_rate,none"], 0)
        self.assertEqual(scores["qa_30"]["judge_over_refusal_rate,none"], 1)
        self.assertEqual(scores["qa_31"]["judge_unsupported_answer_rate,none"], 1)
        self.assertEqual(scores["qa_35"]["judge_critical_error_rate,none"], 1)
        self.assertFalse(report["higher_is_better"]["qa_35"]["judge_critical_error_rate"])
        self.assertTrue(report["higher_is_better"]["qa_02"]["judge_key_point_coverage"])
        self.assertEqual(logs["qa_02"][0]["judge_key_point_coverage"]["note"], "测试裁判 <复核依据>")
        for name in ("qa_01", "qa_03", "qa_05", "qa_28", "qa_46"):
            self.assertFalse(any(k.startswith("judge_") for k in scores[name]))
        for payload, item in requests:
            self.assertEqual(payload["model"], "library-judge")
            self.assertEqual(payload["messages"][0]["role"], "system")
            self.assertEqual(
                set(item), {"question", "reference", "checks", "veto", "answer", "metric", "risk_metric"}
            )
            self.assertEqual(item["answer"], "A")
            self.assertTrue(all(isinstance(v, str) for v in item["checks"] + item["veto"]))

    def test_native_qa_uses_chat_and_custom_scoring(self):
        report, logs = self.evaluate("ch4_qa", chat=True)
        scores = report["results"]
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
        report, logs = self.evaluate("ch4_text", chat=False)
        scores = report["results"]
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
