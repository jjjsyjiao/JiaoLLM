# 第四章 · 模型评估

[返回系列目录](../README.md) · [评测任务与指标详解](./eval/README.md) · [查看 60 个子任务](./eval/blueprint.csv)

微调后的模型更容易预测领域文本里的下一个词，它回答业务问题时也会更准确吗？如果用户没给全条件，模型会追问，还是直接给出一个答案？

本章用 **Qwen3.5-2B、LoRA 和 lm-evaluation-harness** 做一次对照实验。给原模型和微调后的模型相同的题目，检查逐题作答，再看同一种指标在微调前后的变化。

| 层次 | 要回答的问题 | 本章怎么测 |
| --- | --- | --- |
| 通用能力 | 模型原有能力有没有变化？ | 内置 C-Eval 验证集与 XCOPA 中文测试集，分别看准确率 |
| 领域能力 | 能否掌握术语、理解文档、应用流程和规则？ | 6 个分组、29 个子任务，其中 5 项是文本建模诊断 |
| 业务可靠性 | 缺少信息时会追问吗？条件变化时能否改判？ | 6 个分组、31 个子任务，单列误拒、无依据回答和关键错误 |

**本章可以独立运行。** [第三章](../第三章%20微调/README.md)使用 MiniMind。本章请准备 Qwen3.5-2B 及其对应的 LoRA 适配器。公开样本围绕虚构的青禾图书馆编写，仅用于学习评估流程。仓库不包含 Qwen 权重、真实业务数据和模型作答。

## 1. 安装并检查评测流程

以下命令在本章目录执行，适用于 macOS 和 Linux。建议创建单独的 Python 3.13 虚拟环境。Apple Silicon 环境固定使用 PyTorch 2.15.0。使用 NVIDIA 显卡时，请先按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/)选择与驱动匹配的版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试使用真实的 harness 任务加载和聚合逻辑，以固定响应代替模型推理。它会检查全部 60 个自定义任务、场景统计、复核和报告，不需要模型权重。显示 `OK` 说明测试通过，测试分数不能用来衡量模型。

## 2. 先跑原模型

下载完整的 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 到本地。已有完整模型可以跳过下载，给训练、评估等命令加上 `--model-dir /path/to/Qwen3.5-2B`。

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
python eval/run.py --model base --tasks qa_01 qa_03 --out out/first
```

打开 `out/first/report.html`。第一题比较四个候选字母的条件对数似然，第二题要求模型直接生成一个数字。展开题目可以看到参考答案、实际回答和得分。只跑原模型无需适配器。

## 3. 准备 LoRA 适配器

**已有适配器**　将同一底座训练得到的 `adapter_config.json` 和 `adapter_model.safetensors` 放在 `out/adapter/`，或在下一节添加 `--adapter-dir /path/to/adapter`。保留原始底座与适配器两份文件。合并模型不能再重复挂载同一份 LoRA。

**从示例训练**　[示例数据](./dataset/example.jsonl)有 14 条对话，展开为 15 轮监督问答。先检查格式和分词，再进行短训练。

```bash
python trainer/train_lora.py --check-data --data dataset/example.jsonl
python trainer/train_lora.py --data dataset/example.jsonl
```

[训练脚本](./trainer/train_lora.py)只在语言层的注意力和前馈投影上训练 LoRA。视觉模块和底座保持冻结。默认 3 轮，每批 1 条，累积 8 批后更新一次，学习率 `1e-4`，`rank=8`、`alpha=16`、`dropout=0.05`。末尾不足 8 批也会更新，因此示例一共更新 6 步。训练完成后适配器在 `out/adapter/`。

训练只计算当轮助手回复与结束标记的损失。输入和回答合计超过默认 512 个词元时会跳过该轮，请查看终端里的跳过数。可以调整 `--max-length`，再执行 `--check-data`。

## 4. 对照评估

### 领域能力和业务可靠性

```bash
python eval/run.py --train-data dataset/example.jsonl --out out/compare
```

默认先运行底座，再单独加载同一底座和 LoRA。使用零样例、关闭思考、贪心生成，默认最多生成 640 个词元。`--train-data` 用于排查题干与训练问句、滚动文本与训练回答的规范化完全重复。它无法识别所有同义改写或同一文档的内容重合。

只想检查一个分组时，可运行 `python eval/run.py --tasks reliability_refusal --out out/refusal`。内存紧张可加 `--batch-size 1`。脚本自动选择 CUDA、Apple MPS 或 CPU，也可加 `--device cpu` 明确指定。

### 通用能力

首次准备两份公开数据时需要联网。[下载脚本](./eval/public_data.py)使用固定的数据集版本并核对文件摘要，缓存保存在 `public_cache/`。之后评测可离线运行。

```bash
python eval/public_data.py
python eval/run.py --tasks ceval-valid xcopa_zh --out out/general
```

[C-Eval](https://huggingface.co/datasets/ceval/ceval-exam)使用 52 个学科共 1,346 道验证题，[XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa)使用 500 道中文测试题。按框架内置模板比较候选，均为 0-shot，不拼业务系统提示。两个基准各自按题计算准确率。

想让三个层次出现在同一份报告里，可以用下面一条命令替代本节的两次评测。先准备好上面的公开数据缓存。

```bash
python eval/run.py --tasks domain_capability business_reliability ceval-valid xcopa_zh \
  --train-data dataset/example.jsonl --out out/all
```

## 5. 读懂报告

结果保存在 `--out` 指定的目录。换模型或改题后请选新的目录，脚本会拒绝覆盖已有实验。

| 文件 | 用途 |
| --- | --- |
| `report.html` | 直接在浏览器中打开。查看总体、分组和任务分数，可搜索自定义题目的回答 |
| `summary.json` | 保存各项分数、样本或场景数和前后差值。比率差以小数保存，网页换算成百分点 |
| `base.jsonl`、`lora.jsonl` | 每个已评模型一份。自定义题保留逐题作答，内置题保留题号、候选得分和判分 |
| `run.json` | 模型与题库摘要、评测参数、随机种子和软件版本 |
| `review.jsonl`、`mapping.json` | 双模型评估含开放题时生成。仅向复核者提供前者，后者保存 A/B 身份映射 |

先看指标的方向和分母，再展开样本。严格通过率要求同场景的所有问法都通过。要点覆盖率允许部分命中。困惑度反映参考文本的可预测性，不能据此推断问答通过率。各项单独报告，不把不同任务的分数直接相加。

开放题先按规则筛查，正则表达式可能误判否定句和同义表达。**误拒率和无依据回答率在复核前显示为“待复核”**。按[匿名复核说明](./eval/README.md#5-匿名复核)填写题单后可离线生成 `report_reviewed.html`，保留原始初筛报告。

## 6. 替换成自己的数据

1. **训练集** 放在 `dataset/train.jsonl`。每行一个 JSON 对象，支持 `messages` 多轮对话和 `instruction`、可选 `input`、`output` 格式。用 `python trainer/train_lora.py --check-data` 检查。另开实验时指定 `--output-dir out/my_run`。
2. **业务提示** 参考 [demo.example.json](./dataset/demo.example.json)，把自己的 `name`、`system` 和 `examples` 写入 `dataset/demo.json`。评测也可用 `--system "你的系统提示词"` 指定，或用 `--system ""` 去掉系统提示。
3. **评测集** 单独准备，放在 `eval/data/` 或用 `--data-dir` 指定。可以只做一个任务。参照[四类题的字段、判分和示例](./eval/README.md)，用 `--tasks` 选择已有题目的任务。按文档、版本或场景切分训练集和评测集，避免用训练原题验证泛化。
4. **版本对比** 固定题库、提示、解码参数和判分标准。记录改对和改错的题目。示例题量很小，不宜据此判断真实业务是否可以上线。

内部题目、日志和报告可能含原文。[本章的忽略规则](./.gitignore)覆盖了默认的自备数据、权重和输出目录。公开示例文件会被 Git 跟踪，请把自己的内容放入单独的本地目录。

## 7. 网页对话与模型合并

```bash
python scripts/web_demo.py
```

打开 [本机演示页](http://127.0.0.1:8503)，可以比较同一问题在原模型和 LoRA 上的回答。网页对话适合逐条观察，批量指标使用 `eval/run.py` 计算。需要独立模型时运行 `python export/merge_lora.py`，在 CPU 上合并并写入 `out/merged/`，请额外预留至少 5 GB 磁盘空间。

| 代码 | 适合从这里读起 |
| --- | --- |
| [训练](./trainer/train_lora.py) · [数据处理](./utils/sft_data.py) · [损失](./trainer/loss.py) | 一条多轮对话如何拆成训练样本 |
| [任务构建](./eval/build.py) · [评分](./eval/scoring.py) | 一行题目如何变成 harness 请求和单题分数 |
| [模型推理](./eval/inference.py) · [评测入口](./eval/run.py) | 两版模型如何在同一批题上运行 |
| [匿名复核](./eval/review.py) · [报告](./eval/report.py) | 如何按任务和场景汇总，并复查具体回答 |
| [网页演示](./scripts/web_demo.py) · [合并导出](./export/merge_lora.py) | 如何切换适配器与合并模型 |

本章使用 [lm-evaluation-harness v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13)。依赖版本见 [requirements.txt](./requirements.txt)。
