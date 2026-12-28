"""评估本地 Qwen3.5-2B 原模型和 LoRA，保留可复核的逐题结果。"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import tempfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")

from eval import build, public_data
from eval.build import ROOT, digest


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    build.data_args(cli)
    cli.add_argument("--model", choices=["base", "lora", "both"], default="both")
    cli.add_argument("--adapter-dir", type=Path, default=ROOT / "out/adapter")
    cli.add_argument("--cache", type=Path, default=public_data.CACHE, help="两个内置基准的离线缓存")
    cli.add_argument("--system", help="业务题的系统提示词。默认读取演示配置，传空字符串则不添加")
    cli.add_argument("--device", default="auto", help="auto、cuda、mps 或 cpu")
    cli.add_argument("--batch-size", type=int, default=2)
    cli.add_argument("--full-logits", action="store_true", help="禁用候选 logits 的显存优化")
    cli.add_argument("--out", type=Path, required=True, help="本次评测的空目录")
    args = cli.parse_args()
    if not 0 < args.max_new_tokens < 4096 or args.batch_size <= 0:
        cli.error("batch-size 必须为正，生成长度应在 1 到 4095 之间")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        cli.error("为保留历史评测，请用 --out 指定新的空目录")
    return args


def main(args):
    import numpy as np
    import torch

    from eval.inference import custom, general, load_lm, load_tasks
    from utils.lora_utils import (
        DEMO_CONFIG,
        check_adapter,
        load_tokenizer,
        select_device,
        select_dtype,
        weight_files,
    )

    modes = ["base", "lora"] if args.model == "both" else [args.model]
    if "lora" in modes:
        check_adapter(args.adapter_dir)
    public = [t for t in public_data.NAMES if t in args.tasks]
    selected = build.select([t for t in args.tasks if t not in public])
    args.device = select_device(args.device)
    tok = load_tokenizer(args.model_dir)
    using_examples = args.data_dir.resolve() == (build.HERE / "examples").resolve()
    use_config = using_examples or DEMO_CONFIG.name != "demo.example.json"
    if selected and args.system is None and use_config and DEMO_CONFIG.is_file():
        args.system = json.loads(DEMO_CONFIG.read_text(encoding="utf-8")).get("system")
    system = args.system or None
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="qwen-eval-") as tmp:
        if selected:
            path = build.build(
                Path(tmp), args.data_dir, selected, tok, args.max_new_tokens, args.train_data
            )
        manifest = {
            "models": modes,
            "example_bank": bool(selected) and using_examples,
            "tasks": args.tasks,
            "device": str(args.device),
            "dtype": str(select_dtype(args.device)),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "system": system if selected else None,
            "enable_thinking": False,
            "num_fewshot": 0,
            "do_sample": False,
            "seed": 42,
            "full_logits": args.full_logits,
            "versions": {
                pkg: importlib.metadata.version(pkg)
                for pkg in ("lm-eval", "torch", "transformers", "peft", "datasets")
            },
            "base_weights": {p.name: digest(p) for p in weight_files(args.model_dir)},
            "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
            "inputs": {p.name: digest(p) for p in sorted(Path(tmp).glob("fixtures/*.jsonl"))},
            "code": {
                p.name: digest(p) for p in [*sorted(build.HERE.glob("*.py")), build.HERE / "blueprint.csv"]
            },
        }
        if args.train_data and selected:
            manifest["checked_training_data"] = digest(args.train_data)
        if "lora" in modes:
            manifest["adapter"] = {
                f: digest(args.adapter_dir / f)
                for f in ("adapter_model.safetensors", "adapter_config.json")
            }
        if public:
            if not (args.cache / "manifest.json").is_file():
                raise FileNotFoundError("请先用 python eval/public_data.py 准备内置评测集")
            manifest["public_cache"] = digest(args.cache / "manifest.json")

        for mode in modes:
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            print(f"正在评估 {mode} · {args.device} · {manifest['dtype']}", flush=True)
            lm = load_lm(args, tok, mode)
            rows = []
            with torch.inference_mode():
                if selected:
                    rows.extend(
                        custom(lm, load_tasks(path, selected), selected, system, args.max_new_tokens)
                    )
                for name in public:
                    rows.extend(general(lm, name, public_data.load_public(args.cache, name)))
            target = args.out / (mode + ".jsonl")
            build.write_lines(target, rows)
            manifest[mode + "_sha256"] = digest(target)
            print(f"{mode} 已保存 {len(rows)} 条任务结果", flush=True)
            del lm
            gc.collect()
            if args.device.type == "mps":
                torch.mps.empty_cache()
            elif args.device.type == "cuda":
                torch.cuda.empty_cache()
        (args.out / "run.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    from eval.report import report

    report(args.out)


if __name__ == "__main__":
    try:
        main(arguments())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
