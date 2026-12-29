# 第四章 · 模型评估

[返回系列目录](../README.md) · [基础实战 · CLI 命令行](./eval/custom/README.md) · [进阶实战 · Python API](./eval/README.md) · [60 个任务索引](./eval/custom/blueprint.csv)

微调后，模型能不能回答更多业务问题？在依据不足时，它会追问、说明限制，还是给出没有依据的承诺？本章用 **Qwen3.5-2B 和 lm-evaluation-harness** 对比微调前后的表现。

| 实战 | 从哪里开始 | 得到什么 |
| --- | --- | --- |
| [基础实战 · CLI 命令行](#基础实战cli-命令行) | 用 `lm_eval` 选择[内置基准](#用内置基准评估通用能力)或两个自定义基准，分别评估底座和 LoRA | 原生 JSON 汇总和逐题记录。可在同一轮增加[裁判评分](./eval/custom/README.md#llm-as-a-judge) |
| [进阶实战 · Python API](#进阶实战python-api) | 打开 [eval/compare.py](./eval/compare.py)，在代码里选择模型与任务 | 规则、[LLM 裁判](./eval/README.md#llm-as-a-judge)和[人工复核](./eval/README.md#5-匿名复核)可分别生成 HTML 对比报告 |

两种方式独立运行。评估自定义任务时，两者直接读取 [eval/custom/](./eval/custom/) 下的同一套配置和样本，评测前无需生成或导出。通用能力评估使用框架内置任务。

**只想看两种模型怎么回答**，先按默认命令跑规则评测。**想判断同义表达、额外承诺或误拒**，再看 [LLM-as-a-Judge](#llm-as-a-judge)。裁判默认关闭，原有的离线评分和匿名人工复核都能独立使用。

```text
eval/
├── custom/
│   ├── _domain_capability.yaml       领域能力基准
│   ├── _business_reliability.yaml    业务可靠性基准
│   ├── _domain_knowledge.yaml        领域基础知识分组
│   ├── …                             其余分组、60 个子任务的 YAML 和配套 JSONL
│   ├── passages.jsonl                三个滚动文本任务共用的段落
│   ├── continuation.py               让固定续写保留原始上下文
│   ├── open_answer.yml               开放题共用的任务配置
│   ├── judge.py                      裁判提示词、请求和原生 CLI 指标
│   ├── scoring.py                    自定义单题评分和场景聚合
│   └── blueprint.csv                 任务、分组、数据文件及指标索引
├── compare.py                        进阶实战的 Python 入口
├── run.py                            组织实验，依次运行两版模型
├── inference.py                      加载任务和模型，调用 harness
├── report.py                         汇总与生成对比报告
└── review.py                         裁判补评、匿名配对和复核校验
```

| 层次 | 要回答的问题 | 本章怎么测 |
| --- | --- | --- |
| 通用能力 | 模型原有能力有没有变化？ | CLI 可选 MMLU、C-Eval 和 XCOPA 中文版。Python 对比报告使用后两个基准 |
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

测试无需下载模型或提供密钥。基础篇在临时目录创建一个微型模型，实际运行 `lm_eval` 命令。进阶篇使用固定响应检查全部 60 个自定义任务、场景统计、复核和报告。裁判接口测试会在 `127.0.0.1` 的随机端口启动临时服务，退出时关闭。测试分数不能衡量 Qwen 的能力。

下载完整的 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 到本地。已有模型可以跳过下载。使用其他本地路径时，在命令行中修改 `pretrained`，在 Python 代码中修改 `model_dir`。

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
```

## 准备 LoRA 适配器

只评估原模型可以跳过本节。已有适配器时，将同一底座训练得到的 `adapter_config.json` 和 `adapter_model.safetensors` 放在 `out/adapter/`。底座仍放在 `models/Qwen3.5-2B/`。如果使用其他位置，在命令行修改 `peft`，在代码中修改 `adapter_dir`。

**从示例训练**　[示例数据](./dataset/example.jsonl)有 14 条对话，展开为 15 轮监督问答。先检查格式和分词，再进行短训练。

```bash
python trainer/train_lora.py --check-data --data dataset/example.jsonl
python trainer/train_lora.py --data dataset/example.jsonl
```

[训练脚本](./trainer/train_lora.py)只在语言层的注意力和前馈投影上训练 LoRA。视觉模块和底座保持冻结。默认 3 轮，每批 1 条，累积 8 批后更新一次，学习率 `1e-4`，`rank=8`、`alpha=16`、`dropout=0.05`。末尾不足 8 批也会更新，因此示例一共更新 6 步。训练完成后适配器在 `out/adapter/`。

训练只计算当轮助手回复与结束标记的损失。输入和回答合计超过默认 512 个词元时会跳过该轮，请查看终端里的跳过数。可以调整 `--max-length`，再执行 `--check-data`。

## LLM-as-a-Judge

两种入口都可以请另一个模型给开放题评分。开启前需要一个已部署的 Chat Completions 兼容服务，支持 JSON 对象输出。设置 `JUDGE_BASE_URL` 指向服务根路径，例如 `http://127.0.0.1:8000/v1`。服务要求认证时另设 `JUDGE_API_KEY`。将示例中的 `library-judge` 换成实际裁判模型名。

| 入口 | 如何启用 | 去哪里看结果 |
| --- | --- | --- |
| [原生 CLI 的完整命令](./eval/custom/README.md#llm-as-a-judge) | 在评估两个自定义基准的命令中加 `--metadata judge_model=library-judge` | 同一份 `results_*.json` 同时包含规则分和 `judge_` 开头的裁判分，逐题文件中包含理由 |
| [Python API 新实验](./eval/README.md#新实验同时生成两份报告) | `Config(judge_model="library-judge", ...)` | 保留 `report.html`，另外生成 `report_judge.html` |
| [已有 Python 作答补评](./eval/README.md#给已有作答补评或中断续评) | `python eval/report.py out/api-pair --judge-model library-judge` | 复用已有作答和已完成的裁判评分，无需重新运行原模型或 LoRA |
| [人工复核](./eval/README.md#5-匿名复核) | 独立填写匿名题单并用 `--grades` 导入 | 单独生成 `report_reviewed.html` |

完整题库每版模型有 53 条开放题回答需要语义评判。选择题、精确匹配和文本诊断保留原评分。只有启用裁判后才会向指定服务发送问题、参考答案、判据说明和回答。公司内部评测请使用获准的裁判服务，并抽查裁判与人工判定不一致的题目。

## 基础实战（CLI 命令行）

第一次使用 `lm_eval` 时，可以对照[CLI 参数详解](./eval/custom/README.md#cli-参数详解)阅读下面的命令。

下面两条命令分别评估原模型和微调后的模型，每条都跑完两个自定义基准。`--tasks business_reliability domain_capability` 会展开[业务可靠性](./eval/custom/_business_reliability.yaml)的 31 个子任务和[领域能力](./eval/custom/_domain_capability.yaml)的 29 个子任务。只测其中一个基准时，保留对应的名称即可。

### 原模型

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom \
  --tasks business_reliability domain_capability \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/base
```

### 微调后的模型

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom \
  --tasks business_reliability domain_capability \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/lora
```

### 怎么读这两条命令

| 要看什么 | 命令中的参数 |
| --- | --- |
| [评估哪版模型](./eval/custom/README.md#模型与权重) | `--model` 选择加载后端。`--model_args` 中的 `pretrained` 指定同一个底座，微调模型额外加 `peft=out/adapter` |
| [评哪些题](./eval/custom/README.md#任务选择与题量) | `--include_path` 指向自定义 YAML 目录，`--tasks` 填两个顶层分组名。`--num_fewshot 0` 表示不加示范题。若要每个子任务只试跑一题，可额外加 `--limit 1` |
| [怎样构造输入和生成回答](./eval/custom/README.md#聊天模板与生成) | `--apply_chat_template` 套用聊天模板，`--system_instruction` 提供系统指令。`--gen_kwargs` 给生成题指定两个结束符 |
| [怎样运行](./eval/custom/README.md#运行设备与结果保存) | `--device cpu` 在 CPU 上运行，`--batch_size 1` 每批处理一个推理请求，`--seed 42` 固定随机种子 |
| [去哪里看分数](./eval/custom/README.md#3-选择题和生成题如何打分) | `--output_path` 指定结果目录，`results_*.json` 保存汇总。加上 `--log_samples` 还会保存 `samples_*.jsonl` 逐题记录 |

两版模型的结果分别保存在 `out/cli/base/` 和 `out/cli/lora/` 下。每版共 60 个子任务、74 条评测记录。55 个问答任务使用聊天模板，5 个文本诊断任务直接对原文评分。详见[如何核对两个基准的结果](./eval/custom/README.md#4-核对两个基准的结果)。

### 用内置基准评估通用能力

用 `--tasks mmlu ceval-valid xcopa_zh` 同时选择 MMLU、C-Eval 和 XCOPA 中文版。首次运行时，原生 CLI 通过 Hugging Face Datasets 获取公开数据。两版模型都使用内置模板和 0-shot，可以省去 `--include_path`、`--apply_chat_template`、`--system_instruction` 和 `--gen_kwargs`。

沿用文章中的 [MMLU 示例](./eval/custom/README.md#mmlu-的任务层级)，只需替换下面两条命令中的 `--tasks` 参数。`--tasks mmlu` 评估全部 57 个学科，`--tasks mmlu_stem` 只评 STEM 分组，`--tasks mmlu_abstract_algebra` 只评抽象代数。首次练习建议先看[三题试跑命令](./eval/custom/README.md#先用原模型试跑三题)。

**原模型**

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --tasks mmlu ceval-valid xcopa_zh \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/general-base
```

**微调后的模型**

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --tasks mmlu ceval-valid xcopa_zh \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/general-lora
```

在两版模型各自的 `results_*.json` 中，MMLU 总准确率看 `groups["mmlu"]["acc,none"]`，抽象代数准确率看 `results["mmlu_abstract_algebra"]["acc,none"]`。其他分组和基准的字段见[基础篇的结果对照表](./eval/custom/README.md#读取两份结果)。

## 进阶实战（Python API）

打开 [eval/compare.py](./eval/compare.py)。这个 Python 示例默认用两道题演示如何顺序加载原模型和 LoRA，调用 `evaluator.evaluate()` 并写出对比报告。想与上面的 CLI 评测范围一致，可直接使用[两个完整基准的 Python 示例](#对比全部自定义任务)。两种入口可以独立运行。

```bash
python eval/compare.py
```

打开 **`out/api-pair/report.html`**，展开两道题，比较两版回答和单题得分。候选对数似然和命中的知识点分别保存在 `base.jsonl`、`lora.jsonl` 的 `scores` 和 `hits` 字段中。

### 对比全部自定义任务

下面的 Python 代码可以在第四章根目录的解释器或 Notebook 中直接运行。它会按任务类型分批处理，自动为选择题和生成题应用聊天模板，固定续写与滚动评分保留原文。

```python
from eval.files import ROOT
from eval.run import Config, evaluate_models

experiment = Config(
    model="both",
    tasks=("domain_capability", "business_reliability"),
    train_data=ROOT / "dataset/example.jsonl",
    device="auto",
    batch_size=2,
    out=ROOT / "out/compare",
)
report_path = evaluate_models(experiment)
print(report_path)
```

`device="auto"` 按 CUDA、Apple MPS、CPU 的顺序选择可用设备。内存紧张时把 `batch_size` 设为 1。核对 CLI 和 API 的逐题结果时，使用同一设备、精度、批量大小、题库和系统指令。`train_data` 用于检查规范化完全重复的题干或段落，不能排除同义改写。使用自己的 LoRA 时可改成实际训练集路径，没有训练集可省略这个参数。

### 加入通用能力评估

Python API 通过下方脚本下载并校验固定版本的公开数据，后续评测从 `public_cache/` 读取。只使用[原生 CLI](#用内置基准评估通用能力)时，跳过这一步。

```bash
python eval/public_data.py
```

把上面代码中的 `tasks` 改成 `("domain_capability", "business_reliability", "ceval-valid", "xcopa_zh")`，`out` 改为 `ROOT / "out/all"`，即可在同一报告中查看三个层次。只测通用能力时使用 `("ceval-valid", "xcopa_zh")`。

[C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) 使用 52 个学科、1,346 道验证题，[XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa) 使用 500 道中文测试题。两者均使用框架内置模板，0-shot，不加业务系统指令，按基准分别汇总准确率。

### 读懂 API 报告

结果保存在 `Config.out` 指定的目录。换模型或改题后请选新的目录，脚本会拒绝覆盖已有实验。

| 文件 | 用途 |
| --- | --- |
| `report.html` | 直接在浏览器中打开。查看总体、分组和任务分数，可搜索自定义题目的回答 |
| `report_judge.html`、`summary_judge.json`、`judge.jsonl` | 启用裁判后生成。分别保存对比报告、指标汇总与逐题判分理由 |
| `report_reviewed.html`、`summary_reviewed.json` | 导入匿名人工评分后生成的报告与汇总 |
| `summary.json` | 保存各项分数、样本或场景数和前后差值。比率差以小数保存，网页换算成百分点 |
| `base.jsonl`、`lora.jsonl` | 每个已评模型一份。自定义题保留逐题作答，内置题保留题号、候选得分和判分 |
| `run.json` | 模型与题库摘要、评测参数、随机种子和软件版本 |
| `review.jsonl`、`mapping.json` | 双模型评估含开放题时生成。仅向复核者提供前者，后者保存 A/B 身份映射 |

先看指标的方向和分母，再展开样本。严格通过率要求同场景的所有问法都通过。要点覆盖率允许部分命中。困惑度反映参考文本的可预测性，不能据此推断问答通过率。各项单独报告，不把不同任务的分数直接相加。

开放题先按规则筛查，正则表达式可能误判否定句和同义表达。**误拒率和无依据回答率在规则报告中显示为“待复核”**。开启 LLM 裁判或导入人工复核结果后，相应报告会按各自的适用题目统计这两项指标。

## 替换成自己的数据

- **训练数据**　将 UTF-8 JSONL 放在 `dataset/train.jsonl`，每行支持 `messages` 多轮对话或 `instruction`、可选 `input`、`output` 格式。用 `python trainer/train_lora.py --check-data` 检查。
- **评测数据**　先看[自备题库示例](./eval/README.md#2-用一个任务接入自己的题库)，再准备对应的 YAML 和 JSONL。按文档、版本或场景切分训练集和评测集。
- **系统提示**　公开题库使用 [demo.example.json](./dataset/demo.example.json) 的 `system`。CLI 通过 `--system_instruction` 指定，Python 用 `Config(system=...)` 指定。使用私有题库时，可以直接传入业务提示或准备 `dataset/demo.json`。
- **保存实验**　固定题库、提示、解码参数和评分标准，重点检查改对和改错的题目。内部题目、日志和作答可能含业务原文。公开样本由 Git 跟踪，自备数据请放在[已忽略](./.gitignore)的 `private/` 目录。

## 网页对话与模型合并

```bash
python scripts/web_demo.py
```

打开 [本机演示页](http://127.0.0.1:8503)，可以比较同一问题在原模型和 LoRA 上的回答。网页对话适合逐条观察，批量指标使用 `eval/run.py` 计算。需要独立模型时运行 `python export/merge_lora.py`，在 CPU 上合并并写入 `out/merged/`，请额外预留至少 5 GB 磁盘空间。

| 代码 | 适合从这里读起 |
| --- | --- |
| [原生命令](./eval/custom/README.md) · [任务索引](./eval/custom/blueprint.csv) | 如何指定模型、任务和配置目录 |
| [训练](./trainer/train_lora.py) · [数据处理](./utils/sft_data.py) · [损失](./trainer/loss.py) | 一条多轮对话如何拆成训练样本 |
| [业务可靠性](./eval/custom/_business_reliability.yaml) · [领域能力](./eval/custom/_domain_capability.yaml) · [评分函数](./eval/custom/scoring.py) | 如何从基准找到分组、子任务与评分规则 |
| [模型推理](./eval/inference.py) · [评测入口](./eval/run.py) | 两版模型如何在同一批题上运行 |
| [LLM 裁判](./eval/custom/judge.py) · [匿名复核](./eval/review.py) · [报告](./eval/report.py) | 如何判定开放题、按任务和场景汇总，并复查具体回答 |
| [网页演示](./scripts/web_demo.py) · [合并导出](./export/merge_lora.py) | 如何切换适配器与合并模型 |

本章使用 [lm-evaluation-harness v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13)。依赖版本见 [requirements.txt](./requirements.txt)。
