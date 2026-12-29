"""通过 Python API 在同一套静态任务上运行 Qwen3.5-2B 原模型和 LoRA。"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")

from eval import checks, public_data
from eval.files import CUSTOM, HERE, ROOT, digest, write_lines


@dataclass
class Config:
    out: Path
    tasks: tuple[str, ...] = ("domain_capability", "business_reliability")
    model: str = "both"
    model_dir: Path = ROOT / "models/Qwen3.5-2B"
    adapter_dir: Path = ROOT / "out/adapter"
    custom_dir: Path = CUSTOM
    train_data: Path | None = None
    cache: Path = public_data.CACHE
    system: str | None = None
    device: str = "auto"
    batch_size: int = 2
    max_new_tokens: int | None = None
    full_logits: bool = False
    judge_model: str | None = None


def arguments():
    """保留已有实验的参数入口。直接调用 Python API 时传入 Config 即可。"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="本次评测的空目录")
    cli.add_argument("--tasks", nargs="+", default=Config.tasks, help="基准、分组、标签或任务名")
    cli.add_argument("--model", choices=["base", "lora", "both"], default=Config.model)
    cli.add_argument("--model-dir", type=Path, default=Config.model_dir)
    cli.add_argument("--adapter-dir", type=Path, default=Config.adapter_dir)
    cli.add_argument("--custom-dir", type=Path, default=CUSTOM, help="含自定义 YAML 的目录")
    cli.add_argument("--train-data", type=Path, help="筛查与训练问答完全重复的题目和段落")
    cli.add_argument("--cache", type=Path, default=Config.cache, help="内置基准的离线缓存")
    cli.add_argument("--system", help="业务系统提示词。传空字符串则不添加")
    cli.add_argument("--device", default=Config.device, help="auto、cuda、mps 或 cpu")
    cli.add_argument("--batch-size", type=int, default=Config.batch_size)
    cli.add_argument("--max-new-tokens", type=int, help="覆盖生成题 YAML 的 max_gen_toks")
    cli.add_argument("--full-logits", action="store_true", help="禁用候选 logits 的显存优化")
    cli.add_argument("--judge-model", help="规则评分完成后，再用指定裁判模型评估开放题")
    return Config(**vars(cli.parse_args()))


def evaluate_models(config: Config) -> Path:
    """顺序运行所选模型，输出逐题明细、指标汇总和 HTML 报告，返回报告路径。"""
    import numpy as np
    import torch

    from eval.inference import custom, general, load_lm, load_tasks, task_rows
    from eval.report import report
    from utils.lora_utils import (
        check_adapter,
        load_tokenizer,
        select_device,
        select_dtype,
        weight_files,
    )

    if config.model not in ("base", "lora", "both") or not config.tasks or isinstance(config.tasks, str):
        raise ValueError("model 应为 base、lora 或 both，tasks 应为非空的任务列表或元组")
    if config.batch_size <= 0 or (
        config.max_new_tokens is not None and not 0 < config.max_new_tokens < 4096
    ):
        raise ValueError("batch_size 必须为正，生成长度应在 1 到 4095 之间")
    out = Path(config.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("为保留历史评测，请指定新的空目录")
    modes = ["base", "lora"] if config.model == "both" else [config.model]
    args = replace(config, device=select_device(config.device))
    if "lora" in modes:
        check_adapter(args.adapter_dir)
    public = [t for t in public_data.NAMES if t in args.tasks]
    names = [t for t in args.tasks if t not in public]
    if public and not (args.cache / "manifest.json").is_file():
        raise FileNotFoundError("请先用 python eval/public_data.py 准备内置评测集")

    tok = load_tokenizer(args.model_dir)
    using_examples = bool(names) and args.custom_dir.resolve() == CUSTOM
    system = args.system
    if names and system is None:
        prompt_file = ROOT / "dataset" / ("demo.example.json" if using_examples else "demo.json")
        if prompt_file.is_file():
            system = json.loads(prompt_file.read_text(encoding="utf-8")).get("system")
    system = system or None
    manifest = {
        "models": modes,
        "example_bank": using_examples,
        "tasks": args.tasks,
        "device": str(args.device),
        "dtype": str(select_dtype(args.device)),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "system": system if names else None,
        "enable_thinking": False,
        "num_fewshot": 0,
        "do_sample": False,
        "seed": 42,
        "full_logits": args.full_logits,
        "judge_model": args.judge_model,
        "versions": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("lm-eval", "torch", "transformers", "peft", "datasets")
        },
        "base_weights": {p.name: digest(p) for p in weight_files(args.model_dir)},
        "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        "code": {p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
    }
    if args.train_data and names:
        manifest["checked_training_data"] = digest(args.train_data)
    if "lora" in modes:
        manifest["adapter"] = {
            f: digest(args.adapter_dir / f) for f in ("adapter_model.safetensors", "adapter_config.json")
        }
    if public:
        manifest["public_cache"] = digest(args.cache / "manifest.json")

    for mode in modes:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if names:
            # harness 会在任务实例中保存请求与回答。每个模型分别加载相同的文件。
            tasks = load_tasks(names, args.custom_dir, args.max_new_tokens)
            specs = task_rows(tasks)
            checks.check_data(tasks, specs, tok, args.train_data)
            inputs = {
                n: digest(ROOT / t.get_config("dataset_kwargs")["data_files"]["test"])
                for n, t in tasks.items()
            }
            configs = {
                p.name: digest(p)
                for p in sorted(args.custom_dir.iterdir())
                if p.suffix in (".py", ".yaml", ".yml")
            }
            if (
                manifest.setdefault("inputs", inputs) != inputs
                or manifest.setdefault("configs", configs) != configs
            ):
                raise ValueError("评测期间题库或任务配置发生变化，请用同一版本重新对比")
            manifest["generation_limits"] = {
                n: t.get_config("generation_kwargs")["max_gen_toks"]
                for n, t in tasks.items()
                if t.OUTPUT_TYPE == "generate_until"
            }
        out.mkdir(exist_ok=True, parents=True)
        print(f"正在评估 {mode} · {args.device} · {manifest['dtype']}", flush=True)
        lm = load_lm(args, tok, mode)
        rows = []
        with torch.inference_mode():
            if names:
                rows.extend(custom(lm, tasks, specs, system))
            for name in public:
                rows.extend(general(lm, name, public_data.load_public(args.cache, name)))
        target = out / (mode + ".jsonl")
        write_lines(target, rows)
        manifest[mode + "_sha256"] = digest(target)
        print(f"{mode} 已保存 {len(rows)} 条任务结果", flush=True)
        del lm
        gc.collect()
        if args.device.type == "mps":
            torch.mps.empty_cache()
        elif args.device.type == "cuda":
            torch.cuda.empty_cache()

    (out / "run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    initial = report(out)
    if args.judge_model is not None:
        return report(out, judge_model=args.judge_model)
    return initial


if __name__ == "__main__":
    try:
        evaluate_models(arguments())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
