"""训练、合并和网页演示共用的本地路径与加载逻辑。"""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

# 也阻止第三方库在缺少文件时尝试访问 Hub。
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen3.5-2B"
DATASET_DIR = ROOT / "dataset"
DATA_PATH = DATASET_DIR / "train.jsonl"
DEMO_CONFIG = DATASET_DIR / "demo.json"
if not DEMO_CONFIG.exists() and not DATA_PATH.exists():
    DEMO_CONFIG = DATASET_DIR / "demo.example.json"
OUTPUT_DIR = ROOT / "out"
ADAPTER_DIR = OUTPUT_DIR / "adapter"
MERGED_DIR = OUTPUT_DIR / "merged"


def select_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_dtype(device, name="auto"):
    if name != "auto":
        return getattr(torch, name)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "mps" and torch.backends.mps.is_macos_or_newer(14, 0):
        return torch.bfloat16
    return torch.float32


def weight_files(folder):
    """按索引找齐本地分片，排除下载器的 .incomplete 临时文件。"""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = [folder / name for name in sorted(set(mapping.values()))]
    else:
        files = [folder / "model.safetensors"]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(f"缺少本地权重 {file}，请确认模型路径及下载进度。")
    if not files:
        raise ValueError(f"权重索引为空，检查 {index}")
    return files


def load_tokenizer(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到本地模型目录 {folder}，请用 --model-dir 指定。")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if not tokenizer.chat_template or tokenizer.pad_token_id is None:
        raise ValueError(f"{folder} 缺少聊天模板或填充词元。")
    return tokenizer


def load_base(folder, dtype):
    weight_files(folder)
    if (folder / "adapter_config.json").exists():
        raise ValueError(f"{folder} 包含适配器配置，请将基础模型和适配器分别存放。")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        dtype=dtype,
        output_loading_info=True,
    )
    # 防止把视觉权重缺失、部分层随机初始化的模型继续用于训练或合并。
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"模型缺少权重或维度不匹配，请检查 {folder} 和加载日志。")
    return model


def check_adapter(folder):
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"找不到 {folder / name}，请先训练或指定已有的适配器目录。")


def load_adapter(base, folder):
    check_adapter(folder)
    return PeftModel.from_pretrained(
        base,
        str(folder),
        local_files_only=True,
        is_trainable=False,
        strict_adapter_check="error",
    )


def stop_ids(tokenizer):
    # Qwen3.5 的对话结束符与文本结束符不同。
    return list(dict.fromkeys([tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.pad_token_id]))


def check_destination(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"为保留已有文件，请用 --output-dir 指定新的输出目录。已存在 {path}")


@contextmanager
def save_directory(path):
    """在同一磁盘的临时目录写完后再发布，网页不会读到写了一半的文件。"""
    check_destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as temp:
        yield Path(temp)
        Path(temp).replace(path)
