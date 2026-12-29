# JiaoLLM · LLM 三个训练阶段的原理与实战

一段文本怎样变成模型能读懂的数字？模型怎样学会预测下一个词，又怎样学会按要求回答问题？微调结束后，怎么判断它真的答得更好了？

这套教程面向想动手训练大语言模型的同学。我们先用 PyTorch 写一个小型 Transformer，再把 **预训练、微调、强化学习** 三个训练阶段串起来。学完微调，先在第四章做一次模型评估，看看哪些能力有提升、哪些问题仍然存在，再进入第五章的强化学习。

**[从第一章开始](./第一章%20Transformer/README.md)** · **[直接做模型评估](./第四章%20模型评估/README.md)** · [下载全部源码](https://github.com/jjjsyjiao/JiaoLLM/archive/refs/heads/main.zip)

## 章节目录

| 章节 | 跟着做什么 | 配套资料 |
| --- | --- | --- |
| [第一章 · Transformer](./第一章%20Transformer/README.md) | 手写词嵌入、注意力和前馈网络，观察下一词元的概率 | [模型代码](./第一章%20Transformer/jiao_transformer.py) · [讲义 PDF](./第一章%20Transformer/LLM三个训练阶段的原理与实战——Transformer架构.pdf) |
| [第二章 · 预训练](./第二章%20预训练/README.md) | 从文本训练 MiniMind，导出 Hugging Face 格式并运行网页演示 | [训练代码](./第二章%20预训练/trainer/) · [讲义 PDF](./第二章%20预训练/LLM训练原理与实战-预训练.pdf) |
| [第三章 · 微调](./第三章%20微调/README.md) | 在同一个 MiniMind 底座上分别做全量 SFT 和 LoRA 微调，对比生成效果 | [训练代码](./第三章%20微调/trainer/) · [预训练权重](./第三章%20微调/out/pretrain_512.pth) |
| [第四章 · 模型评估](./第四章%20模型评估/README.md) | 用 Qwen3.5-2B 对比微调前后的通用能力、领域能力和业务可靠性 | [基础实战 · CLI 命令行](./第四章%20模型评估/eval/custom/README.md) · [进阶实战 · Python API](./第四章%20模型评估/eval/README.md) · [60 个子任务与指标](./第四章%20模型评估/eval/custom/blueprint.csv) |
| [第五章 · 强化学习](./第五章%20强化学习/) | 学习怎样利用反馈改进回答 | 待更新 |

## 从哪里开始

**第一次接触 Transformer**　把「今天 / 天气 / 预报」换成「今天 / 天气 / 不错」，模型读到「天气」时，对下一个词的预测会变吗？第一章用一个两层模型做实验。按[环境准备步骤](./第一章%20Transformer/README.md)安装 PyTorch 后，在仓库根目录运行以下命令。普通电脑的 CPU 就能完成，无需下载权重。

```bash
cd "第一章 Transformer"
python jiao_transformer.py
```

**想从头训练一个小模型**　从[第二章](./第二章%20预训练/README.md)开始准备文本、训练并保存权重。也可以直接使用[第三章](./第三章%20微调/README.md)附带的预训练权重练习微调。两章的训练数据按各自 README 下载。

**想验证微调有没有用**　[第四章](./第四章%20模型评估/README.md)可以独立运行。[基础实战](./第四章%20模型评估/eval/custom/README.md)用原生 `lm_eval` 命令分别评估原模型和 LoRA，可选[内置的 MMLU、C-Eval 和 XCOPA 中文版](./第四章%20模型评估/eval/custom/README.md#5-选择内置基准)或自定义任务。[进阶实战](./第四章%20模型评估/eval/README.md)在 [compare.py](./第四章%20模型评估/eval/compare.py) 中调用 Python API，生成逐题对比报告，再做匿名复核。两种入口都可以启用 [LLM-as-a-Judge](./第四章%20模型评估/README.md#llm-as-a-judge)，也可以只用默认的规则评分。自定义基准共用 [eval/custom](./第四章%20模型评估/eval/custom/) 中的配置、题库和评分函数。可以先跑离线测试，无需下载权重。第三章的 MiniMind 与第四章的 Qwen 架构不同，两章请分别准备环境和权重。

## 推荐学习资料

如果想先了解大语言模型从训练到对话的全过程，推荐 Andrej Karpathy 的[《深入浅出像 ChatGPT 这样的大模型》中文字幕版](https://www.bilibili.com/video/BV1HZgKzPEiG/)。看完可以带着问题回到每章的小实验。

## 代码来源与致谢

前三章的教学代码参考 [MiniMind](https://github.com/jingyaogong/minimind) 的[模型实现](https://github.com/jingyaogong/minimind/blob/4e35fb9da8aa9de05704ef146656584f9e916a69/model/model_minimind.py)，各章保留了 [Apache 2.0 许可文本](./第一章%20Transformer/MiniMind-LICENSE.txt)。第四章使用 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)、[PEFT](https://github.com/huggingface/peft) 和 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13)。感谢这些开源项目的贡献者。

如果这套教程对你有帮助，欢迎给 [JiaoLLM](https://github.com/jjjsyjiao/JiaoLLM) 点个 Star。
