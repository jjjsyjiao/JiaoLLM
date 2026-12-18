from pathlib import Path

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parent


def convert_to_hf(checkpoint, save_dir):
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")

    config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, tie_word_embeddings=True)
    model = MiniMindForCausalLM(config).eval()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # 拒绝缺少 Q/K 归一化等参数的其他版本权重。
    model.load_state_dict(state_dict, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    print(f"已保存到 {save_dir}。")


if __name__ == "__main__":
    convert_to_hf(ROOT / "out/pretrain_512.pth", ROOT / "pretrain_512")
