import json
from torch.utils.data import Dataset
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # 构建输入文本
        # padding ：不足 max_length 的部分用 pad token 补齐，保证每条样本长度一致，方便组批。
        # （PAD token对应tokenizer.json内，"id": 0 的<|endoftext|>"）
        # truncation=True：超过 max_length 的部分截断丢弃。
        # return_tensors='pt'：返回 PyTorch 张量
        encoding = self.tokenizer(
            str(sample['text']),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        # 注意！！！encoding里面有 input_ids、attention_mask 等字段。此处只用了input_ids。
        # attention_mask是注意力掩码，和input_ids形状一致。用处：计算注意力时 pad 位置不参与计算。
        input_ids = encoding.input_ids.squeeze()
        # 逐元素比较，得到布尔张量：非 pad 位置为 True，pad 位置为 False。用处：告诉损失函数哪些位置是真实 token、哪些是补齐的 pad，pad 位置不算损失
        loss_mask = (input_ids != self.tokenizer.pad_token_id)

        # X 是 取input_ids中前 max_length -1 个元素
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        # Y 是 取input_ids中后 max_length -1 个元素
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        #这样 X[t] 和 Y[t] 的关系是：Y[t] 是 X[t] 的下一个 token。这就是因果语言模型的“下一个 token 预测”目标。

        # loss_mask 和 Y 对齐，取后 max_length-1 个位置
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)
        return X, Y, loss_mask



if __name__ == "__main__":
    pass
