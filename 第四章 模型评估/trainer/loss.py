"""只对当轮助手回复计算监督微调损失。"""

from torch.nn import functional as F


def answer_loss(model, batch, device):
    """第 t 个位置预测第 t+1 个词元，只为有效回答计算大词表上的 logits。"""
    labels = batch["labels"].to(device)
    next_tokens = F.pad(labels[:, 1:], (0, 1), value=-100)
    keep = next_tokens != -100
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        use_cache=False,
        logits_to_keep=keep,
    ).logits
    return F.cross_entropy(logits.float(), next_tokens[keep], reduction="sum")
