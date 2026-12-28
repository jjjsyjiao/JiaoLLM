"""Qwen3.5 纯文本指令微调。训练与网页对话共用关闭思考模式的提示词模板。"""

import json
import re
import warnings
from array import array
from pathlib import Path

import torch
from torch.utils.data import Dataset

# 防止正文中的控制符被模板当成角色边界、工具调用或多模态占位符。
_CONTROL = re.compile(r"<\|[^<>\s]+\|>|</?(?:think|tool_call|tool_response|tts_\w+)>")


def _messages(record):
    """把 instruction/input/output 转成与 messages 相同的格式。"""
    if not isinstance(record, dict):
        raise ValueError("每行必须是 JSON 对象")
    if "messages" in record:
        return record["messages"]
    instruction, extra = record.get("instruction"), record.get("input", "")
    if not isinstance(instruction, str) or not instruction.strip() or not isinstance(extra, str):
        raise ValueError("需要 messages 或非空 instruction，input 可省略且必须是字符串")
    question = instruction.strip() + ("\n" + extra.strip() if extra.strip() else "")
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": record.get("output")},
    ]


def _validate(messages, last_role):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空列表")
    expected = "user"
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{i}] 必须是对象")
        role, content = msg.get("role"), msg.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages[{i}].content（或 output）必须是非空文本")
        if _CONTROL.search(content) or msg.get("tool_calls") or msg.get("reasoning_content"):
            raise ValueError(f"messages[{i}] 请仅提供正文，去掉控制符、工具调用和思考内容")
        if i == 0 and role == "system":
            continue
        if role != expected:
            raise ValueError(f"messages[{i}].role 应为 {expected}")
        expected = "assistant" if role == "user" else "user"
    if messages[-1]["role"] != last_role:
        raise ValueError(f"对话必须以 {last_role} 结尾")


def _render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prompt_ids(tokenizer, messages) -> list[int]:
    """网页推理用的历史消息和当前问题，最后一条必须来自用户。"""
    _validate(messages, "user")
    return _render_prompt(tokenizer, messages)


def _turns(tokenizer, messages, end_id):
    _validate(messages, "assistant")
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        # 模板只在当前轮加空的 <think> 块。逐轮渲染，避免历史轮错位。
        prefix = _render_prompt(tokenizer, messages[:i])
        answer = tokenizer.encode(msg["content"].strip(), add_special_tokens=False)
        if not answer:
            raise ValueError(f"messages[{i}] 回复分词后为空")
        yield prefix, answer + [end_id]


class SFTDataset(Dataset):
    """每个助手轮生成一条样本，历史对话只作上下文。超长的轮次整轮跳过。"""

    def __init__(self, path, tokenizer, max_length):
        self.samples = []
        self.num_records = self.skipped = 0
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if end_id is None or end_id == tokenizer.unk_token_id:
            raise ValueError("分词器缺少 Qwen 对话结束符 <|im_end|>")

        with Path(path).open("rb") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                self.num_records += 1
                try:
                    messages = _messages(json.loads(line))
                    for prefix, target in _turns(tokenizer, messages, end_id):
                        if len(prefix) + len(target) > max_length:
                            self.skipped += 1
                            continue
                        # 只缓存一份紧凑的 token 编号，组批前再创建掩码。
                        ids = array("I", prefix + target)
                        self.samples.append((ids, len(prefix)))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path} 第 {line_no} 行：{exc}") from exc

        if not self.samples:
            raise ValueError(
                f"{path} 没有可训练的样本，超出 max_length={max_length} 的有 {self.skipped} 轮"
            )
        if self.skipped:
            warnings.warn(
                f"{path} 已跳过 {self.skipped} 轮超过 max_length={max_length} 的问答", stacklevel=2
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ids, start = self.samples[index]
        ids = ids.tolist()
        # 标签与原词元对齐，由训练脚本在计算损失时移位。-100 表示忽略该位置。
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": [-100] * start + ids[start:],
        }


class SFTCollator:
    """按当前批次最长样本右侧补齐，填充位置不计入损失。"""

    def __init__(self, pad_token_id):
        self.padding = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100}

    def __call__(self, batch):
        width = max(len(row["input_ids"]) for row in batch)
        return {
            key: torch.tensor(
                [row[key] + [pad] * (width - len(row[key])) for row in batch], dtype=torch.long
            )
            for key, pad in self.padding.items()
        }
