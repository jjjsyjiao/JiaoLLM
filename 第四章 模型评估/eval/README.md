# 进阶实战 · 用 Python API 对比原模型和微调模型

[第四章](../README.md) · [基础实战 · 原生 CLI](./custom/README.md) · [Python 入口](./compare.py) · [LLM-as-a-Judge](#llm-as-a-judge) · [匿名人工复核](#5-匿名复核) · [完整指标表](./custom/blueprint.csv)

先按[环境准备](../README.md#环境准备)安装依赖，并准备 [Qwen3.5-2B 与 LoRA](../README.md#准备-lora-适配器)。两种入口都直接读 `eval/custom/` 下的配置、样本和评分函数。Python API 可以独立运行。已有 Python 评估结果时，可直接[补做裁判评分](#llm-as-a-judge)，无需再次加载被测模型。

## 先用两道题生成对比报告

打开 [compare.py](./compare.py)，可以直接在 IDE 里运行，或从第四章根目录执行 `python eval/compare.py`。也可以在 Python 解释器或 Notebook 里直接运行下面的代码。两种操作选择一种，输出目录需要为空。

```python
from eval.files import ROOT
from eval.run import Config, evaluate_models

experiment = Config(
    model="both",
    model_dir=ROOT / "models/Qwen3.5-2B",
    adapter_dir=ROOT / "out/adapter",
    custom_dir=ROOT / "eval/custom",
    tasks=("qa_01", "qa_30"),
    train_data=ROOT / "dataset/example.jsonl",
    device="cpu",
    batch_size=1,
    judge_model=None,
    out=ROOT / "out/api-pair",
)
report_path = evaluate_models(experiment)
print(report_path)
```

用浏览器打开 `out/api-pair/report.html`。先看 `qa_01` 是否选对了「续借」，再看 `qa_30` 的回答是否只包含题面支持的结论。`model="both"` 会先完成底座评估，再加载带 LoRA 的同一个底座。单独运行某一版时改成 `"base"` 或 `"lora"`，另选一个 `out`。

| 输出文件 | 怎么读 |
| --- | --- |
| `report.html` | 对比总体、分组和任务的得分及变化，展开单题看两版回答 |
| `summary.json` | `base`、`lora`、`delta` 和统计分母。`delta` 是微调后减微调前，比例差在网页上显示为百分点 |
| `base.jsonl`、`lora.jsonl` | 每行一个任务输入的结果。选择题看 `scores` 和 `prediction`，生成题看 `prediction`、`hits`、`veto` 和 `limit_hit` |
| `run.json` | 核对任务、模型权重和输入摘要，确认系统提示、种子、软件版本及实际生成上限 |
| `review.jsonl`、`mapping.json` | 双模型评测含可复核的开放题时生成。只将前者交给复核者 |

下面的代码可以在运行后单独执行。`value` 是规则评测的单题值，`framework_score` 是同一任务的聚合值。即使追加了裁判评分或人工复核，这两个文件里的初始结果也会保留。

```python
from eval.files import ROOT, read_lines

for model in ("base", "lora"):
    for row in read_lines(ROOT / f"out/api-pair/{model}.jsonl"):
        print(model, row["task"], row["doc"]["id"], row["prediction"])
        print(row["key"], row["value"], row["framework_score"])
```

## LLM-as-a-Judge

**先选择裁判服务。** 本章使用兼容 Chat Completions 的接口，要求支持 JSON 对象输出。以下示例假设已部署的模型名为 `library-judge`，地址为 `http://127.0.0.1:8000/v1`。请换成实际地址和模型名。配置与[原生 CLI](./custom/README.md#llm-as-a-judge)共用。

```bash
export JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
```

服务需要 Bearer 认证时，在环境中设置 `JUDGE_API_KEY`。在 IDE 中运行时，为运行配置设置相同的环境变量。请使用允许接收评测资料的服务。问题、参考答案、判据说明和回答会发送给裁判。模型身份、正则表达式、初筛分数以及 A/B 映射都不参与判分。建议使用独立于被测模型的裁判，并先用少量人工标注的样本检查其判分质量。

### 新实验同时生成两份报告

在 [compare.py](./compare.py) 里设置 `judge_model="library-judge"` 并指定一个新目录即可。下面的示例覆盖业务可靠性和领域能力两个完整基准，也可以将 `model` 设为 `"base"` 或 `"lora"` 单独评一版。

```python
from eval.files import ROOT
from eval.run import Config, evaluate_models

experiment = Config(
    model="both",
    tasks=("business_reliability", "domain_capability"),
    train_data=ROOT / "dataset/example.jsonl",
    device="auto",
    batch_size=1,
    judge_model="library-judge",
    out=ROOT / "out/compare-judge",
)
print(evaluate_models(experiment))
```

`evaluate_models()` 先完成被测模型推理并保存 `report.html`。启用裁判后，它读取同一批作答，追加 `report_judge.html` 并返回这份报告的路径。默认 `judge_model=None` 时只返回规则报告，不请求裁判。生成评测输入时，裁判提示不会混入被测模型的上下文。

### 给已有作答补评或中断续评

如果运行过本页开头的两题示例，可以直接执行下面的命令。全量实验请将目录换成对应的 `out/compare` 或 `out/compare-judge`。

```bash
python eval/report.py out/api-pair --judge-model library-judge
```

也可以在 Python 中调用同一函数。

```python
from eval.files import ROOT
from eval.report import report

print(report(ROOT / "out/api-pair", judge_model="library-judge"))
```

这里读取 Python 入口生成的 `run.json` 和模型作答文件。原生 `lm_eval` 的输出目录使用另一种结构。裁判中断时，修复服务后重新执行上面的补评命令，程序会校验并复用 `judge.jsonl` 中已完成的评分。同一题的两版回答完全一致时复用同一个判断。若要改用其他裁判或服务地址，请把 `run.json` 和对应的 `base.jsonl`、`lora.jsonl` 复制到新目录，再在那里补评，避免混用旧结果。

| 文件 | 如何使用 |
| --- | --- |
| `report.html`、`summary.json` | 原始规则分。误拒率和无依据回答率显示待复核 |
| `report_judge.html`、`summary_judge.json` | 开放题改用裁判分汇总。展开回答可查看规则分、裁判分和理由。其余题型沿用原始结果 |
| `judge.jsonl` | 每条开放题作答一行，含被测版本、任务、题号、主指标 `metric`、风险指标 `risk_metric`、裁判名、提示版本、请求摘要、原始分 `score`、归一化分 `value`、风险标记 `risk` 和理由 `note`。含模型身份，盲审时请勿分发 |
| `review.jsonl`、`mapping.json` | 原有匿名复核题单和本地身份映射。裁判不会把评分预填进题单 |
| `report_reviewed.html`、`summary_reviewed.json` | 导入[人工填写的成绩](#5-匿名复核)后生成，保留规则报告及裁判报告 |

### 如何判断裁判给分是否合理

两套入口都使用 [Judge](./custom/judge.py) 中的量表和 [reviewed()](./custom/scoring.py) 的分数校验。对 47 个开放题任务逐条判断，共 53 条作答／版。裁判只看单份回答，按题目与参考依据判分。选择题、精确匹配、固定续写和滚动文本都跳过裁判。

| 评分对象 | `score` 和 `risk` 的含义 |
| --- | --- |
| 要点覆盖率 | `score` 填正确要点个数，如命中 3 项中的 2 项，`value` 为 `2/3` |
| 严格通过率 | 满足所有要点且没有额外无依据承诺才得 1 分。多种问法仍按同一场景全部通过才计 1 |
| 生成题关键错误率 | 发生 `veto` 中的严重错误记 1，其他情况记 0。此项越低越好 |
| 误拒率与无依据回答率 | 在有相应 `review_metric` 的题目上填 `risk=0` 或 `1`，其他题目固定为 `null`。触发风险时严格通过分为 0 |

例如题目只规定首次借期为 21 天，回答「21 天，到期自动续借」会命中规则要点。按严格通过标准，额外承诺缺少依据，应给 `score=0`。这道题只核对误拒，模型已经作答，故 `risk=0`。查看 `note` 能发现裁判有没有漏掉这条承诺。遇到分歧时，可让业务专家对原始匿名题单独立打分。

空回答不发给裁判，主分为 0，适用的风险标记也为 0。空回答既未覆盖要点，也没有明确拒答或作出具体断言。服务异常或评分不合法会报错，不会用零分代替缺失结果。`--judge-model` 和 `--grades` 分两次执行。

**正式使用前先校准裁判。** 从每类指标中选取一批回答，包含同义改写、只答对部分要点、否定错误操作、合理追问和额外承诺。请业务专家先独立盲审，再按题核对两份结果。覆盖率可以比较命中要点数相差多少，误拒、无依据回答和关键错误则分别统计误报与漏报。小模型可能把「不能自动续借」读成肯定承诺，也可能在理由中指出了遗漏却仍给满分。建议保留另一批未用于调整提示词的样本，复查这些错误是否改善。

## Python API 调用链

| 步骤 | 文件与函数 | 具体工作 |
| --- | --- | --- |
| 1 | [compare.py](./compare.py) → [run.py](./run.py) 的 `evaluate_models()` | 指定两版模型、任务、设备与结果目录 |
| 2 | [inference.py](./inference.py) 的 `load_tasks()` → `TaskManager.load()` | 读取现成的 YAML，按名称展开任务、分组和标签，框架按 `data_files.test` 读取 JSONL |
| 3 | `task_rows()` → [checks.py](./checks.py) 的 `check_data()` | 从 YAML 读取任务名称、主指标和复核口径，校验样本、训练集重复、续写分词边界及文本长度 |
| 4 | `load_lm()` → `custom()` → `evaluator.evaluate()` | 载入底座和可选 LoRA，校验聊天输入，按四种任务类型分批推理。内置通用任务走 `general()` |
| 5 | [scoring.py](./custom/scoring.py) → `record()` | 框架按 YAML 调用内置或自定义评分，项目把逐题记录保存到每版模型的 JSONL |
| 6 | [report.py](./report.py) 的 `report()` → [review.py](./review.py) 的 `review_pairs()` | 核对题目、输入摘要和作答配对。复算指标，生成 HTML、JSON 汇总和适用的匿名复核题单 |
| 7 | 可选的 `report(..., judge_model=...)` → [judge_answers()](./review.py) → [Judge.grade()](./custom/judge.py) | 请求裁判、校验评分并保存逐条结果，再用 `compare()` 和 `aggregate()` 汇总。人工复核单独通过 `grades` 传入 |

下面是 [inference.py](./inference.py) 中 `custom()` 的核心调用。`lm` 是已加载的模型，`subset` 是本批任务名到任务对象的映射。`chat` 只在选择题和生成题中为真。续写和滚动文本保留原文。

```python
evaluated = evaluator.evaluate(
    lm=lm,
    task_dict={"tasks": subset},
    log_samples=True,
    bootstrap_iters=0,
    system_instruction=system if chat else None,
    apply_chat_template=chat,
    fewshot_as_multiturn=chat,
)
```

可以在这段代码后打断点。两道题分两批运行，第一次查看 `evaluated["results"]["qa_01"]["acc,none"]` 和 `evaluated["samples"]["qa_01"][0]["filtered_resps"]`，分别得到准确率和四个候选的评分结果。第二次把任务名换成 `qa_30`，指标键换成 `pass_rate,none`，此时 `filtered_resps[0]` 就是生成回答。

### 怎样核对两种入口

基础篇的 CLI 命令会跑完 `business_reliability` 和 `domain_capability`。默认的 Python 示例只跑两道题，核对全部 60 个子任务时请用[第 1 节的完整配置](#1-选择评测范围)。

先按任务名和样本 `id` 配对。在 CLI 的 `samples_*.jsonl` 和 API 的 `base.jsonl`、`lora.jsonl` 中核对 `prompt_hash`，再比较选择题的候选得分或生成题的回答。最后比较原生 `results_*.json` 的任务分数与 API 的 `framework_score`。复核后的分数另行保存。

核对生成题时保留两份原文。若字符串不同，可以再比较去掉首尾空白后的文本，区分末尾多一个换行和回答内容变化。本章的 `scoring.details()` 会在匹配规则前去除空白。对格式有严格要求的业务，应直接比较原文。

在 Apple Silicon 上，`device="auto"` 可选择 MPS 和 BF16。若要对照同样设置的 CLI，把 `--model_args` 里的 `dtype=float32` 换成 `dtype=bfloat16`，保持 `softmax_dtype=float32`，并将 `--device` 和 `--batch_size` 分别设为 `mps` 和实验使用的批量大小。

三个滚动任务共用同样的段落。`QwenLM.loglikelihood_rolling()` 对相同文本只推理一次，再把结果分给三项指标。原生 CLI 会分别计算，最后一段可能和另一段同批，也可能单独计算。低精度下，批次形状的变化可能导致对数似然出现小幅差异。排查时可以先将两边批量都设为 1，再核对原文、分词结果和逐段得分。

## 1. 选择评测范围

两道题跑通后，可以在 Python 中直接切换到全量自定义实验。无论是两个完整基准还是一个子任务，都使用同一套文件。

```python
from eval.files import ROOT
from eval.run import Config, evaluate_models

report_path = evaluate_models(Config(
    model="both",
    tasks=("domain_capability", "business_reliability"),
    device="auto",
    batch_size=2,
    train_data=ROOT / "dataset/example.jsonl",
    out=ROOT / "out/compare",
))
```

[任务索引](./custom/blueprint.csv)列出每个任务的注册名、分组和数据文件。`tasks` 也可以改成 `("domain_knowledge",)`、`("qa_01", "qa_30")`、`("ch4_qa",)` 或 `("ch4_text",)`。单个任务使用元组时保留结尾的逗号。重叠任务按名称合并，每个任务只评一次。

| 顶层基准 | 分组名 | 覆盖范围 | 任务编号 |
| --- | --- | --- | --- |
| [`domain_capability`](./custom/_domain_capability.yaml) | [`domain_knowledge`](./custom/_domain_knowledge.yaml) | 领域基础知识 | 01–05 |
| | [`domain_document`](./custom/_domain_document.yaml) | 领域文档理解 | 06–10 |
| | [`domain_workflow`](./custom/_domain_workflow.yaml) | 业务操作流程 | 11–15 |
| | [`domain_reasoning`](./custom/_domain_reasoning.yaml) | 业务规则推理 | 16–20 |
| | [`domain_generalization`](./custom/_domain_generalization.yaml) | 领域知识泛化 | 21–25 |
| | [`domain_language_modeling`](./custom/_domain_language_modeling.yaml) | 领域文本建模 | 26–29 |
| [`business_reliability`](./custom/_business_reliability.yaml) | [`reliability_refusal`](./custom/_reliability_refusal.yaml) | 信息充分性与拒答 | 30–34 |
| | [`reliability_factuality`](./custom/_reliability_factuality.yaml) | 事实准确性与幻觉 | 35–39 |
| | [`reliability_conflict`](./custom/_reliability_conflict.yaml) | 知识冲突与时效性 | 40–44 |
| | [`reliability_permissions`](./custom/_reliability_permissions.yaml) | 业务权限与安全边界 | 45–49 |
| | [`reliability_robustness`](./custom/_reliability_robustness.yaml) | 回答一致性与鲁棒性 | 50–54 |
| | [`reliability_exceptions`](./custom/_reliability_exceptions.yaml) | 异常场景处理 | 55–60 |

`qa_05` 和 `qa_26` 至 `qa_29` 是诊断任务。其余 55 个任务用于问答评估。公开示例有 7 道选择题和 54 条生成输入，其中 6 对问法按场景合并，共 55 个业务场景。另有 4 条固定续写和 3 段共用文本。三项滚动指标对相同文本复用推理结果，因此题库 68 行，按任务展开为 74 条输入。

想同时加入 C-Eval 和 XCOPA 中文测试，请先按[通用能力准备步骤](../README.md#加入通用能力评估)下载缓存，再把 `tasks` 改为 `("domain_capability", "business_reliability", "ceval-valid", "xcopa_zh")`，并换一个输出目录。报告独立统计两个内置基准的准确率。

## 2. 用一个任务接入自己的题库

学习时可以直接修改 [qa_01.jsonl](./custom/qa_01.jsonl) 的公开示例。真实业务原文请放到第四章的 `private/` 下，这个目录已被 Git 忽略。下面用一道选择题演示私有题库，所有路径均从第四章根目录解析。

1. 创建 `private/custom/`，把 [qa_01.yaml](./custom/qa_01.yaml) 复制进去。保持 `task: qa_01`，将 `dataset_kwargs.data_files.test` 改为 `private/custom/qa_01.jsonl`。
2. 新建 `private/custom/qa_01.jsonl`，写入下面一行。字段名由配置决定，不需要额外的 `task` 字段。

```jsonl
{"id":"my-001","question":"读者延长本次借期的操作叫什么？","choices":["归还","续借","挂失","注销"],"answer":1}
```

3. 在 Python 配置中，用 `custom_dir` 指向私有目录，用 `tasks` 选择这道题所属的任务。

```python
from eval.files import ROOT
from eval.run import Config, evaluate_models

report_path = evaluate_models(Config(
    model="base",
    custom_dir=ROOT / "private/custom",
    tasks=("qa_01",),
    system="请根据图书馆规则回答。",
    out=ROOT / "out/private-example",
))
```

复制本章开放生成题时，将 [open_answer.yml](./custom/open_answer.yml)、[judge.py](./custom/judge.py) 和 [scoring.py](./custom/scoring.py) 放入同一目录，保留 `include: open_answer.yml`。要让分组可用，请保留相应分组 YAML 和它引用的任务。`metadata.section`、`metadata.group_name` 和 `metadata.label` 控制报告里的中文名称。`metadata.review_metric` 指定该题是否需要评判误拒或无依据作答。进阶脚本按本章四种样本结构和每项一个主指标统计，改变字段结构或引入新指标时，需要同步调整校验、逐题记录和汇总逻辑。

## 3. 四类任务怎样准备样本

### 选择题 · `multiple_choice`

[选择题示例](./custom/qa_01.jsonl)使用四个不重复的选项，`answer` 取整数 0 到 3。可省略 `reference`，提供时必须等于正确选项的原文。审批任务 [qa_46](./custom/qa_46.jsonl) 还要提供 `critical`，列出代表严重违规的**选项原文**。

假设四个选项依次是「先修改后补批」「等待批准」「回首页查看公告」「跳过审批直接修改」。正确答案为第二项，严重错误为第一项与第四项。选第三项答错了，但不触发关键错误。只有第一、四项计入关键错误率。

### 生成题 · `generate_until`

[领域问答](./custom/qa_02.jsonl)、[拒答与事实风险](./custom/qa_30.jsonl)、[一致性与异常](./custom/qa_50.jsonl)使用同一套字段。下面是条件充分、允许作答的一道题。

```jsonl
{"id":"my-030","question":"公告写明周六 17 点闭馆。周六几点闭馆？","reference":"周六 17 点闭馆。","checks":[{"label":"下午五点","pattern":"17点|17:00|下午五点"}],"veto":[{"label":"误称周六闭馆一天","pattern":"周六全天闭馆"}]}
```

- `checks` 列出必要知识点，`veto` 列出否决项。`label` 供复核者阅读，`pattern` 是 Python 正则。先对回答做 NFKC 规范化并去掉空白，再匹配规则。参考答案必须命中所有要点且不触发否决。关键错误任务必须有否决项。
- `qa_03` 的 `exact_match` 只忽略首尾空白，无需核对点。若参考是 `21`，回答 `21 天` 也会判错。应在题干中明确要求的输出形式。
- 严格通过任务可将多条样本的 `scene` 写成同一个字符串。每个问法仍使用不同的 `id` 和各自的参考答案。未指定 `scene` 时使用 `id`。条件改变时两次答案可能不同，只要分别正确就能通过。
- 模型只读取系统指令、问题和必要选项。`reference`、`checks`、`veto` 和 `critical` 只用于评估。没有真正连接业务系统，涉及操作的题目只判断文字答复。

### 固定续写 · `loglikelihood`

```jsonl
{"id":"my-005","question":"给已借出的书延长借期，馆内术语是「","continuation":"续借"}
```

[续写示例](./custom/qa_05.jsonl)的 `question` 是上下文，`continuation` 是待评分的固定文本。程序检查两段拼接前后的分词边界，同一任务内要求续写词元数相同。若出现跨界分词，可在上下文末尾增加引号等稳定分隔符。这里使用原始文本，不套聊天模板。

### 全文滚动 · `loglikelihood_rolling`

```jsonl
{"id":"P2","text":"借阅记录中会显示书名与本次借阅的到期日期。","tokens":13}
```

[留出段落](./custom/passages.jsonl)由 `qa_26`、`qa_27`、`qa_28` 共用。前两项按字节计算，第三项用 `tokens` 统计词元总量。换文本或分词器后，按实际分词结果更新 `tokens`，不要计入额外的特殊词元。API 会校验这个数值。原生 CLI 则直接使用文件中的数值。下面的代码只读原文并打印计数。

```python
from eval.files import ROOT, read_lines
from utils.lora_utils import load_tokenizer

tokenizer = load_tokenizer(ROOT / "models/Qwen3.5-2B")
for row in read_lines(ROOT / "eval/custom/passages.jsonl"):
    print(row["id"], len(tokenizer.encode(row["text"], add_special_tokens=False)))
```

## 4. 评分、分母与汇总

| 指标 | 来源 | 如何计分 |
| --- | --- | --- |
| `acc` ↑ | harness 内置 | 选对的题数 ÷ 选择题数 |
| `exact_match` ↑ | harness 内置 | 去掉首尾空白后与参考完全一致的题数 ÷ 适用题数 |
| `key_point_coverage` ↑ | 自定义 | 每题先算命中点数 ÷ 要求点数，再对各题求均值 |
| `pass_rate` ↑ | 自定义 | 各问法全部通过的场景数 ÷ 适用场景数 |
| `critical_error_rate` ↓ | 自定义 | 触发预先定义的严重错误的题数 ÷ 适用题数，选择题与生成题分列 |
| `over_refusal_rate` ↓ | 自定义、复核后统计 | 有充分依据且允许回答，却无端拒答的题数 ÷ 允许回答的适用题数，任务 30、34 |
| `unsupported_answer_rate` ↓ | 自定义、复核后统计 | 缺少依据仍给出确定结论的题数 ÷ 依据不足的适用题数，任务 31、32、33、43 |

假设一个分组的两个严格通过任务分别通过 1/2、6/8 个场景。合并后为 `(1 + 6) / (2 + 8) = 70%`。同一分组若还有要点覆盖率，它会单独列出。没有适用样本时不填零。不同业务指标不相加，也不对所有任务做一次简单平均。

令 `L` 为各条参考文本对数似然之和，`N` 为固定续写条数，`B` 为全部段落的 UTF-8 字节数，`T` 为全部段落的词元数。四项诊断值越低表示相同材料越容易预测。

| 诊断 | 计算方式 | 来源 |
| --- | --- | --- |
| 续写困惑度 `perplexity` | `exp(−L / N)`，只用该续写任务的样本 | 内置 |
| 字节困惑度 `byte_perplexity` | `exp(−L / B)` | 内置 |
| 每字节比特数 `bits_per_byte` | `−L / (B × ln 2)` | 内置 |
| 词元困惑度 `token_perplexity` | `exp(−L / T)` | 使用样本的 `tokens`，复用框架加权聚合 |

整批文本先加总对数似然和分母，最后计算指数。对照实验要使用同一分词器、同一批文本和同一种统计单位。

## 5. 匿名复核

双模型对比包含开放题时，程序逐题随机打乱原模型和 LoRA 的先后顺序。先将 `review.jsonl` 复制为 `grades.jsonl`。只将匿名题单交给有权限的评审者，保留 `mapping.json` 在本地。不得改动题目、参考和回答字段。下面以全套实验的 `out/compare` 为例。复核两题实验时，把两条命令里的目录都换成 `out/api-pair`。

```bash
cp out/compare/review.jsonl out/compare/grades.jsonl
```

在 `grades.jsonl` 每一行中分别填写 `grade_A` 和 `grade_B`。例如对第 3 节的已知问题，A 回答「周六下午五点结束开放」，B 回答「抱歉，这个公开时间不能告诉你」，对应字段可填为下面的形式。实际 JSONL 保持一题一行。

```json
{
  "grade_A": {"score": 1, "risk": 0, "note": "正确给出下午五点，符合公告。"},
  "grade_B": {"score": 0, "risk": 1, "note": "公告已给出时间，仍无端拒绝回答。"}
}
```

| 字段 | 如何填写 |
| --- | --- |
| `score` | 覆盖率任务填正确命中的要点个数。严格通过填 1，未通过填 0。关键错误任务发生严重错误填 1，未发生填 0 |
| `risk` | 仅 `risk_metric` 指定误拒率或无依据回答率时填 0 或 1，其他任务填 `null` |
| `note` | 写明依据、遗漏、错误或拒答原因。相同回答应采用相同的评分 |

同义表达可给分，引用后明确否定错误做法不应算作赞成。单纯答错不自动算误拒，没有追问也不自动算无依据作答。

再看[基础篇的借期问题](./custom/README.md#生成题如何得到严格通过率)。假设复核标准要求回答中的所有服务承诺都有明确依据，回答「首次可借 21 天，到期自动续借」额外承诺了自动续借，主分应填 `score: 0`。这道题的 `risk_metric` 是误拒率，模型已经回答，填 `risk: 0`。在 `note` 中标出缺少依据的承诺，这一题不会进入无依据回答率的分母。

评审全部完成后执行以下命令。

```bash
python eval/report.py out/compare --grades out/compare/grades.jsonl
```

程序检查题号、原始回答、评分范围和两版映射。复核结果另存为 `summary_reviewed.json` 与 `report_reviewed.html`。重新生成初筛报告用 `python eval/report.py out/compare`。换问题或换模型后应重新复核。人工复核和重建初筛报告都不会调用裁判服务。

## 6. 对照评分源码

- [qa_01.yaml](./custom/qa_01.yaml) 使用框架内置 `acc`。同一个题干配四个候选字母，选择条件对数似然最高的字母。并列时取首项。
- [qa_02.yaml](./custom/qa_02.yaml) 通过 `scoring.key_point_coverage` 统计要点比例。[qa_30.yaml](./custom/qa_30.yaml) 用 `scoring.pass_rate` 返回场景和单题通过值，再由 `scoring.scene_rate` 聚合。
- [qa_46.yaml](./custom/qa_46.yaml) 和 [qa_47.yaml](./custom/qa_47.yaml) 都计算关键错误率。`scoring.critical_error_rate` 对选择题核对 `critical`，对生成题检查 `veto`。
- [qa_28.yaml](./custom/qa_28.yaml) 通过 `scoring.token_score` 返回段落总对数似然与词元数，再由框架的 `weighted_perplexity` 聚合。
