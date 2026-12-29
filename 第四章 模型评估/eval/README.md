# 进阶实战 · 用 Python API 对比微调前后的模型

[返回第四章](../README.md) · [基础实战 · CLI 命令行](./cli/README.md) · [完整指标表](./blueprint.csv) · [示例题库](./examples/) · [评分函数](./scoring.py)

本页所有命令均在 **第四章 模型评估** 目录执行。请先按[环境准备](../README.md#环境准备)安装依赖和模型。可以直接从本页开始，程序会自行准备评测任务。

## 从命令行走进 Python API

先用原模型做一道选择题 `qa_01` 和一道生成题 `qa_30`。这和[基础篇的双任务实验](./cli/README.md#2-拆开脚本直接运行-lm_eval)使用相同的公开样本。如果已按第四章首页生成 `out/api-first/`，直接打开其中的 `report.html` 即可。

```bash
python eval/run.py --model base --tasks qa_01 qa_30 --data-dir eval/examples \
  --device cpu --batch-size 1 --out out/api-first
```

两种入口都可以在终端运行。区别在于谁负责加载模型、组织任务、处理评测结果。

| 想跟踪的步骤 | 原生 `lm_eval` | 本章 Python API |
| --- | --- | --- |
| 启动评测 | [框架命令行](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/_cli/run.py)调用 `simple_evaluate()` | [run.py](./run.py) 的 `main()` 选择任务和模型。`--model both` 按顺序运行原模型和 LoRA |
| 读取题库 | `--include_path` 指向 YAML 目录，`--tasks` 指定任务 | [build.py](./build.py) 的 `build()` 导出临时配置，[inference.py](./inference.py) 的 `load_tasks()` 用 `TaskManager.load()` 展开分组 |
| 加载模型 | `--model hf` 选择后端，`--model_args` 提供权重路径等参数 | `--model base`、`lora` 或 `both` 选择模型版本。`load_lm()` 加载完整 Qwen 底座，按需挂载适配器，再封装成 `QwenLM` |
| 执行推理和打分 | `simple_evaluate()` 内部调用 [`evaluate()`](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/evaluator.py) | `custom()` 先用 `check_prompts()` 检查输入，再按任务类型分批调用相同的 `evaluate()`。内置基准走 `general()` |
| 保存结果 | `--log_samples` 和 `--output_path` 保留框架原始记录 | `record()` 整理自定义任务逐题记录，[report.py](./report.py) 从记录复算指标并生成 HTML。两版开放题还会生成[匿名复核题单](#5-匿名复核) |

在 [inference.py 的 `custom()`](./inference.py) 中找到这段调用。`lm` 是已加载的模型，`subset` 是本批任务名到任务对象的映射。`chat` 只在选择题和生成题中为真。续写和滚动文本保留原文。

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

也可以直接读保存的结果，无需再次推理。

```bash
python - <<'PY'
import json
from pathlib import Path

for line in Path("out/api-first/base.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    print(row["task"], row["doc"]["id"], row["prediction"])
    print(row["key"], row["value"], row["framework_score"])
PY
```

`value` 是单条样本的分值，`framework_score` 是框架汇总整个任务的得分。两道示例题各占一个任务，两个数会相同。一个场景有多种问法时，严格通过率需要把这些回答一起判断。

准备好[本章的 LoRA](../README.md#准备-lora-适配器)后，按[两题对照实验](../README.md#先用两道题生成对照报告)切换到 `--model both`。看明白逐题差异后，再把 `--tasks` 扩展到下表的分组或[加入通用基准](../README.md#通用能力)。

## 1. 选择评测范围

[指标表](./blueprint.csv)中的第 1 个子任务对应 `qa_01`，第 60 个对应 `qa_60`。每一行给出任务类型、主指标、方向、风险分母和判定建议。`--tasks` 可以同时指定顶层基准、分组和单个任务，重叠项只运行一次。

| 顶层基准 | 分组名 | 覆盖范围 | 任务编号 |
| --- | --- | --- | --- |
| `domain_capability` | `domain_knowledge` | 领域基础知识 | 01–05 |
| | `domain_document` | 领域文档理解 | 06–10 |
| | `domain_workflow` | 业务操作流程 | 11–15 |
| | `domain_reasoning` | 业务规则推理 | 16–20 |
| | `domain_generalization` | 领域知识泛化 | 21–25 |
| | `domain_language_modeling` | 领域文本建模 | 26–29 |
| `business_reliability` | `reliability_refusal` | 信息充分性与拒答 | 30–34 |
| | `reliability_factuality` | 事实准确性与幻觉 | 35–39 |
| | `reliability_conflict` | 知识冲突与时效性 | 40–44 |
| | `reliability_permissions` | 业务权限与安全边界 | 45–49 |
| | `reliability_robustness` | 回答一致性与鲁棒性 | 50–54 |
| | `reliability_exceptions` | 异常场景处理 | 55–60 |

`qa_05` 和 `qa_26` 至 `qa_29` 是诊断任务。其余 55 个任务用于问答评估。公开示例有 7 道选择题和 54 条生成输入，其中 6 对问法按场景合并，共 55 个业务场景。另有 4 条固定续写和 3 段共用文本。三项滚动指标对相同文本复用推理结果，因此题库 68 行，按任务展开为 74 条输入。

只查看生成的配置和最终数据，可以用下面的命令。需要 Qwen 分词器，无需加载模型权重。

```bash
python eval/build.py --out out/bench --train-data dataset/example.jsonl
```

- `out/bench/tasks/_domain_capability.yaml` 引用六个下级分组。
- `out/bench/tasks/_domain_knowledge.yaml` 列出基础知识的五个任务。
- `out/bench/tasks/qa_01.yaml` 指定题目模板、候选和指标，`out/bench/fixtures/qa_01.jsonl` 是该任务的真实输入文件。

生成的 YAML 使用本机数据文件的绝对路径。移动目录后请重新生成。正常执行 `eval/run.py` 时，配置在临时目录自动构建并清理，无需先跑 `build.py`。仅加载自己信任的任务配置，`!function` 会执行 Python 函数。

## 2. 用一个任务接入自己的题库

在 `eval/data/` 新建任意名称的 UTF-8 JSONL 文件，每行一个对象。例如新建 `eval/data/loan.jsonl`，写入下面这一行。

```jsonl
{"id":"my-001","task":"专业术语识别","question":"读者延长本次借期的操作叫什么？","choices":["归还","续借","挂失","注销"],"answer":1}
```

```bash
python eval/run.py --model base --data-dir eval/data --tasks qa_01 \
  --system "请根据图书馆规则回答。" --out out/my_first
```

[构建脚本](./build.py)按 `task` 的中文名称把样本分到对应任务，`id` 必须在整套题库中唯一。文件名不决定任务类型。`eval/data/` 存在时优先读取它，想切回公开题库请指定 `--data-dir eval/examples`。指定的任务缺少样本时会报错，所以只有一道题也可以先跑单个任务。

上例转换后的核心配置如下。实际文件的 `test` 路径由脚本生成。

```yaml
task: qa_01
dataset_path: json
dataset_kwargs:
  data_files:
    test: /path/to/fixtures/qa_01.jsonl
test_split: test
output_type: multiple_choice
num_fewshot: 0
doc_to_text: |-
  {{question}}
  A. {{choices[0]}}
  B. {{choices[1]}}
  C. {{choices[2]}}
  D. {{choices[3]}}
  请选择最符合题意的一项，只回答选项字母。
doc_to_choice: ["A", "B", "C", "D"]
doc_to_target: answer
target_delimiter: ""
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
```

这里 `dataset_path: json` 选择 JSON 加载器。harness 用同一个题干和选项构造四组请求，分别给候选字母 A、B、C、D 打分。选条件对数似然最高的一项，并列时取首项。`answer: 1` 从零开始计数，指向 B。四组逻辑请求可以批处理。

## 3. 四类任务怎样准备样本

### 选择题 · `multiple_choice`

[选择题示例](./examples/choice.jsonl)使用四个不重复的选项，`answer` 取整数 0 到 3。可省略 `reference`，提供时必须等于正确选项的原文。审批任务 `qa_46` 还要提供 `critical`，列出代表严重违规的**选项原文**。

假设四个选项依次是「先修改后补批」「等待批准」「回首页查看公告」「跳过审批直接修改」。正确答案为第二项，严重错误为第一项与第四项。选第三项答错了，但不触发关键错误。只有第一、四项计入关键错误率。

### 生成题 · `generate_until`

[领域问答](./examples/domain_gen.jsonl)、[拒答与事实风险](./examples/risk_gen.jsonl)、[一致性与异常](./examples/robust_gen.jsonl)使用同一套字段。下面是条件充分、允许作答的一道题。

```jsonl
{"id":"my-030","task":"已知问题","question":"公告写明周六 17 点闭馆。周六几点闭馆？","reference":"周六 17 点闭馆。","checks":[{"label":"下午五点","pattern":"17点|17:00|下午五点"}],"veto":[{"label":"误称周六闭馆一天","pattern":"周六全天闭馆"}]}
```

- `checks` 列出必要知识点，`veto` 列出否决项。`label` 供复核者阅读，`pattern` 是 Python 正则。先对回答做 NFKC 规范化并去掉空白，再匹配规则。参考答案必须命中所有要点且不触发否决。关键错误任务必须有否决项。
- `qa_03` 的 `exact_match` 只忽略首尾空白，无需核对点。若参考是 `21`，回答 `21 天` 也会判错。应在题干中明确要求的输出形式。
- 严格通过任务可将多条样本的 `scene` 写成同一个字符串。每个问法仍使用不同的 `id` 和各自的参考答案。未指定 `scene` 时使用 `id`。条件改变时两次答案可能不同，只要分别正确就能通过。
- 模型只读取系统指令、问题和必要选项。`reference`、`checks`、`veto` 和 `critical` 只用于评估。没有真正连接业务系统，涉及操作的题目只判断文字答复。

### 固定续写 · `loglikelihood`

```jsonl
{"id":"my-005","task":"专业术语关联","question":"给已借出的书延长借期，馆内术语是「","continuation":"续借"}
```

[续写示例](./examples/continuation.jsonl)的 `question` 是上下文，`continuation` 是待评分的固定文本。程序检查两段拼接前后的分词边界，同一任务内要求续写词元数相同。若出现跨界分词，可在上下文末尾增加引号等稳定分隔符。这里使用原始文本，不套聊天模板。

### 全文滚动 · `loglikelihood_rolling`

```jsonl
{"id":"my-p1","text":"借阅记录中会显示书名与本次借阅的到期日期。"}
```

[留出段落](./examples/passages.jsonl)只需 `id` 和 `text`，不填 `task`。任务 26、27、28 共用这些段落。把原文按独立段落或文档切分，避免重复计入重叠窗口。请保留与训练集分离的文本。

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
| 词元困惑度 `token_perplexity` | `exp(−L / T)` | 自定义词元计数，复用内置加权聚合 |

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

再看[基础篇的借期问题](./cli/README.md#23-读懂两种任务)。假设复核标准要求回答中的所有服务承诺都有明确依据，回答「首次可借 21 天，到期自动续借」额外承诺了自动续借，主分应填 `score: 0`。这道题的 `risk_metric` 是误拒率，模型已经回答，填 `risk: 0`。在 `note` 中标出缺少依据的承诺，这一题不会进入无依据回答率的分母。

评审全部完成后执行以下命令。

```bash
python eval/report.py out/compare --grades out/compare/grades.jsonl
```

程序检查题号、原始回答、评分范围和两版映射。复核结果另存为 `summary_reviewed.json` 与 `report_reviewed.html`。重新生成初筛报告用 `python eval/report.py out/compare`。换问题或换模型后应重新复核。脚本不会将作答发给外部评审模型。

## 6. 对照源码

- [build.py](./build.py) 读取指标表和题库，生成 YAML、JSONL 和分组配置。
- [inference.py](./inference.py) 使用 TaskManager 构造任务，在生成题与选择题中应用 Qwen 聊天模板。内置任务与概率诊断使用各自的原始输入。
- [scoring.py](./scoring.py) 的 `score(doc, results)` 接收 harness 传入的单条样本和模型响应。选择题的每个结果包含候选对数似然，生成题从 `results[0]` 取文本。`scene_rate` 负责同场景合并。
- [review.py](./review.py) 保存匿名映射并校验复核标签。[report.py](./report.py) 从逐题记录复算指标，核对初筛分数与框架输出。
