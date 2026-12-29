# 第四章 · 模型评估

[返回系列目录](../README.md) · [基础实战 · CLI 命令行](./eval/cli/README.md) · [进阶实战 · Python API](./eval/README.md) · [60 个子任务与指标](./eval/blueprint.csv)

微调后的模型更容易预测领域文本里的下一个词，它回答业务问题时也会更准确吗？如果用户没给全条件，模型会追问，还是直接给出一个答案？

本章用 **Qwen3.5-2B 和 lm-evaluation-harness** 做两次实战。先用一条命令评估 7 道选择题，再跟踪一道选择题和一道生成题的评分过程，最后对比原模型和微调模型的逐题作答。

| 学习路线 | 第一次运行 | 得到什么 |
| --- | --- | --- |
| [基础实战 · CLI 命令行](./eval/cli/README.md) | 用 `lm_eval` 运行 `library_mcq` | 在终端看准确率，在原生 JSONL 里看每题的候选分数 |
| [进阶实战 · Python API](./eval/README.md) | 用 `python eval/run.py` 运行 `qa_01` 和 `qa_30` | 可检索的 HTML 报告。准备 LoRA 后可以配对比较两版作答 |

两条路线可以独立运行。入门选择题直接使用[静态 YAML](./eval/cli/tasks/library_mcq.yaml)。后续两题实验共用[任务表](./eval/blueprint.csv)、[题库](./eval/examples/)、[配置构建](./eval/build.py)与[评分函数](./eval/scoring.py)。最终对照实验覆盖三个层次。

| 层次 | 要回答的问题 | 本章怎么测 |
| --- | --- | --- |
| 通用能力 | 模型原有能力有没有变化？ | 内置 C-Eval 验证集与 XCOPA 中文测试集，分别看准确率 |
| 领域能力 | 能否掌握术语、理解文档、应用流程和规则？ | 6 个分组、29 个子任务，其中 5 项是文本建模诊断 |
| 业务可靠性 | 缺少信息时会追问吗？条件变化时能否改判？ | 6 个分组、31 个子任务，单列误拒、无依据回答和关键错误 |

**评估原模型无需训练。** [第三章](../第三章%20微调/README.md)使用 MiniMind，本章单独准备 Qwen3.5-2B。只有评估微调模型时才需要同一底座的 LoRA。公开样本围绕虚构的青禾图书馆编写，用于学习评估流程。仓库不包含 Qwen 权重、真实业务数据和模型作答。

## 环境准备

请先在仓库根目录执行 `cd "第四章 模型评估"`。本章和两篇实战的命令都从这里运行，适用于 macOS 和 Linux。建议创建单独的 Python 3.13 虚拟环境。Apple Silicon 环境固定使用 PyTorch 2.15.0。使用 NVIDIA 显卡时，请在激活环境后按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/)安装相互匹配的 `torch` 和 `torchvision`，再安装本章依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试无需下载模型。基础篇在临时目录创建一个微型模型，实际运行 `lm_eval` 命令。进阶篇使用固定响应检查全部 60 个自定义任务、场景统计、复核和报告。显示 `OK` 说明流程可用，测试分数不能衡量 Qwen 的能力。

下载完整的 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 到本地。已有模型可以跳过下载。CLI 脚本用 `MODEL_DIR` 指定其他路径，API 入口使用 `--model-dir`。

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
```

## 基础实战（CLI 命令行）

### 用一条命令评估选择题

```bash
lm_eval --model hf \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,enable_thinking=False \
  --tasks library_mcq --include_path eval/cli/tasks \
  --apply_chat_template --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/library-mcq
```

这条命令直接读取 [library_mcq.yaml](./eval/cli/tasks/library_mcq.yaml) 和 [choice.jsonl](./eval/examples/choice.jsonl)，无需先运行项目脚本。终端的 `acc` 等于答对的题数除以 7。逐题结果在 `out/cli/library-mcq/` 下的模型子目录中。该练习只看准确率。

### 加入生成题和自定义评分

```bash
bash eval/cli/run.sh base qa
```

打开 `out/cli/base-qa/bench/tasks/qa_01.yaml`。它把「申请延长借阅时间」做成一道选择题，用 `acc` 判分。再打开 `qa_30.yaml`，看看生成题怎样通过 `!function` 调用自定义评分函数，检查模型能否答出首次借期。

[一键脚本](./eval/cli/run.sh)负责导出配置和执行原生 `lm_eval` 命令。进入 `out/cli/base-qa/results/` 下的模型子目录，先读 `samples_*.jsonl` 的输入与回答，再读 `results_*.json` 的任务得分。

想自己指定模型、任务名或 YAML 目录，可以跟着[原生命令逐步执行](./eval/cli/README.md#2-拆开脚本直接运行-lm_eval)。再运行 `bash eval/cli/run.sh base text`，体验固定续写和全文滚动评分。这组任务直接使用原文。

## 进阶实战（Python API）

### 用同两道题跟一次函数调用

```bash
python eval/run.py --model base --tasks qa_01 qa_30 --data-dir eval/examples \
  --device cpu --batch-size 1 --out out/api-first
```

用浏览器打开 `out/api-first/report.html`。展开两道题，核对模型的选择、生成回答和单题得分。四个选项的对数似然和生成题命中的要点分别保存在 `out/api-first/base.jsonl` 的 `scores` 和 `hits` 中。

要对照 CLI，请使用同一模型、系统指令和题库。若本地已有 `dataset/demo.json` 或 `dataset/train.jsonl`，请使用 `--system` 显式传入[公开示例](./dataset/demo.example.json)里的 `system` 文本。也可以打开 `out/api-first/run.json` 核对实际使用的提示。

[run.py](./eval/run.py) 调度实验，[inference.py](./eval/inference.py) 通过 Python API 调用 `evaluator.evaluate()`。项目自动生成临时任务，不需要先跑 CLI。跟着[进阶篇的调用链与返回值](./eval/README.md#从命令行走进-python-api)查看任务对象、单题评分和分组统计。

### 准备 LoRA 适配器

**已有适配器**　将同一底座训练得到的 `adapter_config.json` 和 `adapter_model.safetensors` 放在 `out/adapter/`。其他位置可用 CLI 的 `ADAPTER_DIR` 或 API 的 `--adapter-dir` 指定。保留原始底座与适配器两份文件。合并模型不能再重复挂载同一份 LoRA。

**从示例训练**　[示例数据](./dataset/example.jsonl)有 14 条对话，展开为 15 轮监督问答。先检查格式和分词，再进行短训练。

```bash
python trainer/train_lora.py --check-data --data dataset/example.jsonl
python trainer/train_lora.py --data dataset/example.jsonl
```

[训练脚本](./trainer/train_lora.py)只在语言层的注意力和前馈投影上训练 LoRA。视觉模块和底座保持冻结。默认 3 轮，每批 1 条，累积 8 批后更新一次，学习率 `1e-4`，`rank=8`、`alpha=16`、`dropout=0.05`。末尾不足 8 批也会更新，因此示例一共更新 6 步。训练完成后适配器在 `out/adapter/`。

训练只计算当轮助手回复与结束标记的损失。输入和回答合计超过默认 512 个词元时会跳过该轮，请查看终端里的跳过数。可以调整 `--max-length`，再执行 `--check-data`。

适配器准备好后，可以先用 `bash eval/cli/run.sh lora qa` 查看单个微调模型的原生结果。本章训练的目标层位于 `model.language_model.layers`，CLI 使用 `hf-multimodal` 加载完整架构。要看到两版模型逐题对照，继续下面的 API 实验。

### 先用两道题生成对照报告

```bash
python eval/run.py --model both --tasks qa_01 qa_30 --data-dir eval/examples \
  --train-data dataset/example.jsonl --device cpu --batch-size 1 --out out/api-pair
```

打开 `out/api-pair/report.html`，比较两版模型的回答。`qa_30` 的严格通过率可以先用规则计算，误拒率要等复核后才能判断。答出借期后，模型有没有额外承诺题面未提到的服务？[这个例子](./eval/cli/README.md#23-读懂两种任务)说明了为什么要同时检查回答和分数。两道题适合查流程，正式评估要扩大覆盖范围。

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

想让三个层次出现在同一份报告里，先准备好上面的公开数据缓存，再用下面一条命令同时运行自定义任务和内置基准。

```bash
python eval/run.py --tasks domain_capability business_reliability ceval-valid xcopa_zh \
  --train-data dataset/example.jsonl --out out/all
```

### 读懂 API 报告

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

## 替换成自己的数据

1. **训练集** 放在 `dataset/train.jsonl`。每行一个 JSON 对象，支持 `messages` 多轮对话和 `instruction`、可选 `input`、`output` 格式。用 `python trainer/train_lora.py --check-data` 检查。另开实验时指定 `--output-dir out/my_run`。
2. **业务提示** 参考 [demo.example.json](./dataset/demo.example.json)，把自己的 `name`、`system` 和 `examples` 写入 `dataset/demo.json`。评测也可用 `--system "你的系统提示词"` 指定，或用 `--system ""` 去掉系统提示。
3. **评测集** 单独准备，放在 `eval/data/` 或用 `--data-dir` 指定。可以只做一个任务。参照[四类题的字段、判分和示例](./eval/README.md)，用 `--tasks` 选择已有题目的任务。按文档、版本或场景切分训练集和评测集，避免用训练原题验证泛化。
4. **版本对比** 固定题库、提示、解码参数和判分标准。记录改对和改错的题目。示例题量很小，不宜据此判断真实业务是否可以上线。

内部题目、日志和报告可能含原文。[本章的忽略规则](./.gitignore)覆盖了默认的自备数据、权重和输出目录。公开示例文件会被 Git 跟踪，请把自己的内容放入单独的本地目录。

## 网页对话与模型合并

```bash
python scripts/web_demo.py
```

打开 [本机演示页](http://127.0.0.1:8503)，可以比较同一问题在原模型和 LoRA 上的回答。网页对话适合逐条观察，批量指标使用 `eval/run.py` 计算。需要独立模型时运行 `python export/merge_lora.py`，在 CPU 上合并并写入 `out/merged/`，请额外预留至少 5 GB 磁盘空间。

| 代码 | 适合从这里读起 |
| --- | --- |
| [CLI 入口](./eval/cli/run.sh) · [原生命令](./eval/cli/README.md) | 如何直接指定模型、任务和配置目录 |
| [训练](./trainer/train_lora.py) · [数据处理](./utils/sft_data.py) · [损失](./trainer/loss.py) | 一条多轮对话如何拆成训练样本 |
| [任务构建](./eval/build.py) · [评分](./eval/scoring.py) | 一行题目如何变成 harness 请求和单题分数 |
| [模型推理](./eval/inference.py) · [评测入口](./eval/run.py) | 两版模型如何在同一批题上运行 |
| [匿名复核](./eval/review.py) · [报告](./eval/report.py) | 如何按任务和场景汇总，并复查具体回答 |
| [网页演示](./scripts/web_demo.py) · [合并导出](./export/merge_lora.py) | 如何切换适配器与合并模型 |

本章使用 [lm-evaluation-harness v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13)。依赖版本见 [requirements.txt](./requirements.txt)。
