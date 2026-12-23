import json
from torch.utils.data import Dataset
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        #助手回复的起始标记。bos_id在当前tokenizer内是多个tokenid
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        #助手回复的结束标记；2
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """构建符合ChatML格式的对话"""
        messages = []
        for i, turn in enumerate(conversations):
            # 保留数据中的角色；仅为未写 role 的旧数据按问答顺序补全。
            role = turn.get('role', 'user' if i % 2 == 0 else 'assistant')
            messages.append({"role": role, "content": turn['content']})
        #apply_chat_template：<|im_start|>user/n今天天气怎么样？<|im_end|><|im_start|>assistant/n我无法获取实时天气。<|im_end|>
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

    #遍历input_ids，找到内部所有bos_id-eos_id段做损失掩码
    def _generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id) #回答开始
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        # 回答结束
                        break
                    end += 1
                #start+1开始是因为，一般start后面跟的是/n，不属于“回答内容”。具体跳过什么取决于模板分词后 start 位置是什么 token。
                #end + len(self.eos_id) + 1；取<|im_end|> +1个token。为什么包含<|im_end|>，模型需要输出<|im_end|>才是会话结束。
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示
        prompt = self._create_chat_prompt(sample['conversations'])
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        #补齐到max_length长度，不足的地方补pad
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))

        # 生成动态损失掩码
        loss_mask = self._generate_loss_mask(input_ids)

        # 构建训练数据
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)  # 对齐预测位置

        return X, Y, loss_mask


if __name__ == "__main__":
    pass
