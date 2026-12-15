# JiaoLLM · LLM 三个训练阶段的原理与实战

把「今天 / 天气 / 预报」换成「今天 / 天气 / 不错」，模型读到「天气」时，对下一个词的预测会变吗？

第一章用一个只有两层的 Transformer 来验证。你可以在普通电脑上运行它，跟着三个词元从输入编号走到输出概率，再改动一个编号，看看哪些位置的预测发生了变化。

**[读第一章教程](./第一章%20Transformer/README.md)** · [查看手写模型](./第一章%20Transformer/jiao_transformer.py) · [下载全部源码](https://github.com/jjjsyjiao/JiaoLLM/archive/refs/heads/main.zip)

## 章节目录

| 章节 | 学习主题 | 进度 |
| --- | --- | --- |
| [第一章 · Transformer](./第一章%20Transformer/) | 词嵌入、注意力、位置编码、前馈网络和下一个词元的预测 | 已发布 |
| 第二章 · 预训练 | 模型如何从文本中学习 | 待更新 |
| 第三章 · 微调 | 模型如何学会遵循指令 | 待更新 |
| 第四章 · 强化学习 | 反馈如何影响模型的回答 | 待更新 |
| 第五章 · 模型部署 | 怎样把训练好的模型运行起来 | 待更新 |

## 第一次运行

1. 下载并解压源码，进入 `第一章 Transformer` 文件夹。
2. 按[安装步骤](./第一章%20Transformer/README.md)准备 Python 和 PyTorch。示例使用 CPU 即可，无需下载模型权重或分词器。
3. 在装好 PyTorch 的环境里运行 `python jiao_transformer.py`。看到三组形状和 16 个概率后，试试教程里的因果掩码实验。

示例模型尚未训练。第一章先看清楚一次预测是怎样算出来的，第二章再学习如何让预测越来越准。

## 代码来源

第一章的模型代码改编自 [MiniMind](https://github.com/jingyaogong/minimind) 的 [模型实现](https://github.com/jingyaogong/minimind/blob/4e35fb9da8aa9de05704ef146656584f9e916a69/model/model_minimind.py)。教学版使用 PyTorch 搭建模型，用 Python 标准库管理配置和输出，补充了中文注释和可直接运行的示例。感谢原项目的贡献者。[查看 MiniMind 的 Apache 2.0 许可文本](./第一章%20Transformer/MiniMind-LICENSE.txt)
