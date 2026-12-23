import argparse
from copy import deepcopy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora

ROOT = Path(__file__).resolve().parent


def convert_to_hf(checkpoint, save_dir, lora_path=None):
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")

    config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, tie_word_embeddings=True)
    model = MiniMindForCausalLM(config).eval()
    # 旧训练 checkpoint 的 config 保存了 MiniMindConfig，仅在本次加载中允许该类。
    with torch.serialization.safe_globals([MiniMindConfig]):
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # 同时支持完整训练 checkpoint 和直接保存的 state_dict。
    state_dict = checkpoint_data.get("model", checkpoint_data)
    # 拒绝缺少 Q/K 归一化等参数的其他版本权重。
    model.load_state_dict(state_dict, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "你好，请介绍一下健康的生活习惯。"}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids

    if lora_path is not None:
        adapter = torch.load(lora_path, map_location="cpu", weights_only=True)
        first_a = next((v for k, v in adapter.items() if k.endswith(".lora.A.weight")), None)
        if first_a is None or first_a.ndim != 2 or first_a.shape[0] < 1:
            raise ValueError("LoRA 权重中缺少有效的 A 矩阵。")
        adapted = deepcopy(model)
        apply_lora(adapted, rank=first_a.shape[0])
        expected = {k: v for k, v in adapted.state_dict().items() if ".lora." in k}
        if adapter.keys() != expected.keys():
            raise ValueError(
                f"LoRA 参数不匹配：缺少 {sorted(expected.keys() - adapter.keys())}；"
                f"多出 {sorted(adapter.keys() - expected.keys())}"
            )
        for name, value in adapter.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"LoRA 参数 {name} 形状不匹配：{value.shape} != {expected[name].shape}")
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"LoRA 参数 {name} 必须是有限的浮点数。")
        adapted.load_state_dict({**adapted.state_dict(), **adapter}, strict=True)

        with torch.inference_mode():
            reference_logits = adapted(ids).logits
            # 本章 LoRA 没有 alpha/rank 缩放：W' = W + B @ A。
            for name, module in adapted.named_modules():
                if hasattr(module, "lora"):
                    model.get_submodule(name).weight.add_(module.lora.B.weight @ module.lora.A.weight)
            torch.testing.assert_close(model(ids).logits, reference_logits, rtol=1e-4, atol=1e-4)
        print("LoRA 合并完成，合并前后的 logits 一致。")

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # 走一遍 web_demo.py 的加载路径，检查共享输出层和位置编码是否正确恢复。
    restored = AutoModelForCausalLM.from_pretrained(
        save_dir, trust_remote_code=True, local_files_only=True
    ).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(ids).logits, model(ids).logits)
    print(f"已保存到 {save_dir}，重新加载后的 logits 与原始模型一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 MiniMind 权重（可选合并 LoRA）打包为 Hugging Face 模型")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "out/pretrain_512.pth",
                        help="基座权重；必须与 LoRA 训练时使用的权重一致")
    parser.add_argument("--lora-path", type=Path, help="可选的 LoRA adapter 权重")
    parser.add_argument("--save-dir", type=Path, help="Hugging Face 模型输出目录")
    args = parser.parse_args()
    save_dir = args.save_dir or ROOT / (
        "minimind-lora-medical-512" if args.lora_path else f"minimind-{args.checkpoint.stem.replace('_', '-')}"
    )
    convert_to_hf(args.checkpoint, save_dir, args.lora_path)
