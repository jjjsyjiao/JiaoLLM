"""在本地 Qwen3.5-2B 上做纯文本 LoRA 监督微调，运行 python trainer/train_lora.py --help 查看参数。"""

import argparse
import json
import math
import re
import sys
from itertools import islice
from pathlib import Path

if not __package__:  # 直接运行脚本时，从本章根目录导入模块。
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader

from trainer.loss import answer_loss
from utils.lora_utils import (
    DATA_PATH,
    MODEL_DIR,
    OUTPUT_DIR,
    check_destination,
    load_base,
    load_tokenizer,
    save_directory,
    select_device,
    select_dtype,
)
from utils.sft_data import SFTCollator, SFTDataset

# 用完整模块路径限制注入范围。视觉编码器和视觉合并层即使有同名投影也不会被选中。
TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|out_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))"
)


def prepare_lora(base, rank, alpha, dropout, checkpointing=True):
    base.requires_grad_(False)
    targets = [
        name
        for name, layer in base.named_modules()
        if isinstance(layer, torch.nn.Linear) and re.fullmatch(TARGETS, name)
    ]
    if not targets:
        raise ValueError("未找到 Qwen3.5 语言层的目标投影，请检查模型版本。")
    if checkpointing:
        # 非重入方式在输入词嵌入被冻结时也能向 LoRA 传递梯度。
        base.model.language_model.activation_checkpointing_enable({"use_reentrant": False})
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGETS,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
    )
    model = get_peft_model(base, config)
    model.train()
    base.model.visual.eval()

    # 每个目标投影恰好只有 A、B 两个矩阵可更新。禁止视觉、嵌入层和输出头意外解冻。
    expected = {f"{name}.lora_{side}.default.weight" for name in targets for side in ("A", "B")}
    actual = {name for name, param in base.named_parameters() if param.requires_grad}
    if actual != expected or any(p.requires_grad for p in base.model.visual.parameters()):
        raise RuntimeError(
            f"可训练参数与 LoRA 目标不符，停止训练。差异示例 {sorted(expected ^ actual)[:4]}"
        )
    print(f"已冻结视觉模块和全部底座参数，向 {len(targets)} 个语言层投影注入 LoRA。")
    model.print_trainable_parameters()
    return model


def save_adapter(model, path, args, step, epoch, loss):
    with save_directory(path) as temp:
        model.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
        record = dict(vars(args), step=step, epoch=epoch, last_loss=loss)
        (temp / "training.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    print(f"已保存 LoRA 参数到 {path}", flush=True)


def train(args):
    if not args.data.is_file():
        raise FileNotFoundError(f"找不到训练数据 {args.data}，请放入 JSONL 文件或用 --data 指定。")
    tokenizer = load_tokenizer(args.model_dir)
    dataset = SFTDataset(args.data, tokenizer, args.max_length)
    print(
        f"读取 {dataset.num_records} 条记录，有效问答 {len(dataset)} 轮，跳过超长问答 {dataset.skipped} 轮。"
    )
    if args.check_data:
        return

    final = args.output_dir / "adapter"
    checkpoints = args.output_dir / "checkpoints"
    check_destination(final)
    if args.save_steps:
        check_destination(checkpoints)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)
    print(f"设备 {device}，底座精度 {dtype}，最终目录 {final}", flush=True)
    base = load_base(args.model_dir, dtype)
    model = prepare_lora(base, args.rank, args.alpha, args.dropout, args.gradient_checkpointing).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sampler = None
    if args.group_by_length:
        from transformers.trainer_pt_utils import LengthGroupedSampler

        sampler = LengthGroupedSampler(args.batch_size, dataset=dataset)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        collate_fn=SFTCollator(tokenizer.pad_token_id),
    )
    total = args.epochs * math.ceil(len(loader) / args.grad_accum)
    if args.max_steps:
        total = min(total, args.max_steps)

    step = 0
    for epoch in range(1, args.epochs + 1):
        epoch_loss, epoch_tokens = 0.0, 0
        batches = iter(loader)
        while group := list(islice(batches, args.grad_accum)):
            # 按本组回答词元总数归一化，最后不足 grad_accum 个批次时也正确更新。
            count = sum((batch["labels"][:, 1:] != -100).sum().item() for batch in group)
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for batch in group:
                part = answer_loss(model, batch, device) / count
                part.backward()
                loss += part.detach().item()
            if not math.isfinite(loss):
                raise FloatingPointError("损失异常，已停止训练。请检查数据或尝试 --dtype float32。")
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            # 不同长度的批次会在 MPS 上积累大量空闲缓存。小内存 Mac 可逐步回收。
            if device.type == "mps" and args.empty_mps_cache:
                torch.mps.empty_cache()
            epoch_loss += loss * count
            epoch_tokens += count
            if step == 1 or step % 10 == 0 or step == total:
                print(f"第 {epoch} 轮  步数 {step}/{total}  loss {loss:.5f}", flush=True)
            if step % math.ceil(len(loader) / args.grad_accum) == 0 or step == total:
                print(
                    f"第 {epoch} 轮累计监督 {epoch_tokens} 个词元，平均损失 {epoch_loss / epoch_tokens:.5f}",
                    flush=True,
                )
            if step == total:
                save_adapter(model, final, args, step, epoch, loss)
                return
            if args.save_steps and step % args.save_steps == 0:
                save_adapter(model, checkpoints / f"step-{step:06d}", args, step, epoch, loss)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="本地 Qwen3.5-2B 目录")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="UTF-8 JSONL 训练文件")
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="保存 adapter 和 checkpoints 的目录"
    )
    parser.add_argument("--check-data", action="store_true", help="只检查数据与分词，不读取模型权重")
    parser.add_argument("--device", default="auto", help="auto、cuda、cuda:0、mps 或 cpu")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto", help="底座精度")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--max-length", type=int, default=512, help="每条样本包含历史和回复的词元数上限")
    parser.add_argument("--batch-size", type=int, default=1, help="单次前向的样本数")
    parser.add_argument(
        "--group-by-length", action="store_true", help="随机分组后将相近长度的样本放在同一批，减少补齐"
    )
    parser.add_argument("--empty-mps-cache", action="store_true", help="每次更新后回收 MPS 空闲缓存")
    parser.add_argument("--grad-accum", type=int, default=8, help="每次更新累积的批次数")
    parser.add_argument("--max-steps", type=int, default=0, help="最多更新几步，0 表示按轮数训练")
    parser.add_argument(
        "--save-steps", type=int, default=100, help="每隔几步保存适配器，0 表示只保存最终结果"
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW 学习率")
    parser.add_argument("--rank", type=int, default=8, help="LoRA 秩")
    parser.add_argument("--alpha", type=int, default=16, help="LoRA 缩放系数的分子")
    parser.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout 概率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="反向时重算激活以降低显存占用",
    )
    args = parser.parse_args()
    if min(args.epochs, args.max_length, args.batch_size, args.grad_accum, args.rank, args.alpha) < 1:
        parser.error("轮数、最大长度、批大小、累积次数、rank 和 alpha 均须为正整数。")
    if min(args.max_steps, args.save_steps) < 0 or not 0 <= args.dropout < 1 or not 0 < args.lr < math.inf:
        parser.error("步数不能为负，dropout 应在 [0, 1) 内，学习率必须是正数。")
    return args


if __name__ == "__main__":
    try:
        train(parse_args())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
