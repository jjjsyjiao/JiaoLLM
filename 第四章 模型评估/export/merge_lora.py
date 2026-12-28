"""把 LoRA 增量合并进本地 Qwen3.5，导出独立的 Hugging Face safetensors 模型。"""

import argparse
import shutil
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors import safe_open

from utils.lora_utils import (
    ADAPTER_DIR,
    MERGED_DIR,
    MODEL_DIR,
    check_adapter,
    check_destination,
    load_adapter,
    load_base,
    load_tokenizer,
    save_directory,
    stop_ids,
    weight_files,
)


def merge(model_dir, adapter_dir, output_dir):
    check_destination(output_dir)
    check_adapter(adapter_dir)
    tokenizer = load_tokenizer(model_dir)
    # CPU 合并无需额外显存，沿用原模型的权重精度。
    base = load_base(model_dir, dtype="auto")
    model = load_adapter(base, adapter_dir).merge_and_unload(safe_merge=True)
    model.generation_config.eos_token_id = stop_ids(tokenizer)
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    state = model.state_dict()
    # 保留原包的视觉权重、Transformers 忽略的 MTP 辅助头和线性注意力中原本为 FP32 的参数。
    for shard in weight_files(model_dir):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in source.keys():
                if name.startswith(("mtp.", "model.visual.")) or name.endswith(
                    (
                        ".linear_attn.A_log",
                        ".linear_attn.norm.weight",
                    )
                ):
                    state[name] = source.get_tensor(name)

    with save_directory(output_dir) as temp:
        # Transformers 5 默认写 safetensors。2B 的 BF16 权重可以放进单个文件。
        model.save_pretrained(temp, state_dict=state, max_shard_size="10GB")
        tokenizer.save_pretrained(temp)
        for name in (
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
            "processor_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "LICENSE",
        ):
            if (model_dir / name).is_file():
                shutil.copyfile(model_dir / name, temp / name)

        keys = set()
        for shard in weight_files(temp):
            with safe_open(shard, framework="pt") as file:
                keys.update(file.keys())
        if not any(k.startswith("model.visual.") for k in keys) or any(".lora_" in k for k in keys):
            raise ValueError("合并校验失败，检查视觉模块和 LoRA 权重。")
        load_tokenizer(temp)
    print(f"已导出完整模型到 {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="训练时使用的本地底座目录")
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR, help="LoRA 适配器目录")
    parser.add_argument("--output-dir", type=Path, default=MERGED_DIR, help="完整模型输出目录")
    args = parser.parse_args()
    try:
        merge(args.model_dir, args.adapter_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
