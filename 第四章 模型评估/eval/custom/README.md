# 基础实战 · 用 lm_eval 命令行分别评估两版 Qwen

[第四章与环境准备](../../README.md#环境准备) · [LLM-as-a-Judge](#llm-as-a-judge) · [CLI 参数详解](#cli-参数详解) · [内置基准命令](#5-选择内置基准) · [60 个自定义任务](./blueprint.csv) · [进阶实战 · Python API](../README.md)

所有命令都从仓库的 `第四章 模型评估/` 目录执行。先准备环境和 Qwen3.5-2B 底座。评估微调模型还需要[同一底座训练的 LoRA](../../README.md#准备-lora-适配器)。

**自定义基准**用 `--include_path eval/custom` 指定配置目录，`--tasks` 后面填顶层 YAML 的 `group` 名。下面两条命令都用 `--tasks business_reliability domain_capability`，分别在原模型和微调后的模型上跑完两个基准。

| 评估范围 | 命令中的任务参数 | 分组数 | 子任务数 | 每版模型的评测记录数 |
| --- | --- | ---: | ---: | ---: |
| [业务可靠性](./_business_reliability.yaml) | `--tasks business_reliability` | 6 | 31 | 36 |
| [领域能力](./_domain_capability.yaml) | `--tasks domain_capability` | 6 | 29 | 38 |
| 两个完整基准 | `--tasks business_reliability domain_capability` | 12 | 60 | 74 |

只测其中一个基准时，在两条命令的 `--tasks` 后删去另一个基准名，保留行尾的 `\`。只测通用能力，直接看[第 5 节的 MMLU、C-Eval 和 XCOPA 中文版](#5-选择内置基准)。

**选择评分方式**　默认使用第 1、2 节的规则评分。需要规则分和裁判分时，直接运行 [LLM-as-a-Judge 的两条命令](#llm-as-a-judge)，同一份作答会得到两套分数。需要匿名人工复核和 HTML 对比报告时，使用[进阶实战](../README.md#5-匿名复核)。

## 1. 评估原模型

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

## 2. 评估微调后的模型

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

两条命令的差别只有 `peft=out/adapter` 和结果目录。两次都用 `hf-multimodal` 加载完整的 Qwen3.5 架构。本章 LoRA 的目标层在 `model.language_model.layers` 下，直接挂到裁掉这层前缀的纯文本模型可能报 `NoMatchingPeftModuleError`。评测只输入文本，处理器仍会加载 `torchvision`。

### LLM-as-a-Judge

原生 `lm_eval` 负责调用被测模型。`--metadata judge_model=library-judge` 将裁判模型名传给本章的[开放题配置](./open_answer.yml)。[OpenAnswerTask.process_results()](./judge.py) 先执行原有[评分函数](./scoring.py)，再请裁判逐条评估同一份回答。省略 `--metadata` 即为规则模式。

**准备裁判服务**　先确认服务已启动，并支持 Chat Completions、`temperature=0` 和 `response_format={"type":"json_object"}`。下面假设服务位于本机 8000 端口，部署名为 `library-judge`。请按实际服务修改地址和两条命令里的模型名。

```bash
export JUDGE_BASE_URL="http://127.0.0.1:8000/v1"
```

程序会在根路径后拼接 `/chat/completions`。本机可用 HTTP，远程使用 HTTPS。需要认证时，通过运行环境或密钥管理工具设置 `JUDGE_API_KEY`，请求使用 Bearer 认证。免鉴权的本地服务可不设置。请勿将密钥写入 YAML、`--metadata`、命令历史或仓库。

**发送哪些数据**　裁判会收到题目、参考答案、要点与否决项的文字说明、指标类型和单份回答。请求不含被测模型名、规则分或 A/B 映射，正文可能含业务原文。内部资料请使用获准的服务，必要时先脱敏。只配置地址和密钥不会启用裁判。

**原模型，规则评分与裁判评分**

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom \
  --tasks business_reliability domain_capability \
  --metadata judge_model=library-judge \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/judge-base
```

**微调模型，规则评分与裁判评分**

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom \
  --tasks business_reliability domain_capability \
  --metadata judge_model=library-judge \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/judge-lora
```

**读结果**　分别打开 `out/cli/judge-base/`、`out/cli/judge-lora/` 下的 `results_*.json`。在 `results` 中按同一子任务对照，`judge_` 前缀的指标来自裁判。开启 `--log_samples` 后，`samples_*.jsonl` 中的裁判主指标保留 `score`、`value`、`risk` 和 `note`，分别表示原始分、归一化单题值、风险标记和判分理由。

| 开放题指标 | 规则汇总字段 | 裁判汇总字段 |
| --- | --- | --- |
| 要点覆盖率 ↑ | `key_point_coverage,none` | `judge_key_point_coverage,none` |
| 严格通过率 ↑ | `pass_rate,none` | `judge_pass_rate,none` |
| 关键错误率 ↓ | `critical_error_rate,none` | `judge_critical_error_rate,none` |
| 误拒率 ↓ | 待语义评判 | `judge_over_refusal_rate,none` |
| 无依据回答率 ↓ | 待语义评判 | `judge_unsupported_answer_rate,none` |

风险指标只在相应子任务中出现。举例说，明明有依据却拒绝回答才算误拒。笼统答错不能直接记为误拒。裁判的判分标准与[人工复核量表](../README.md#5-匿名复核)一致。严格通过率仍按场景统计。

一次完整评估中，每版模型有 47 个开放生成任务、53 条待评回答。每条非空回答通常请求一次裁判。空回答直接记零，未触发明确风险，逐题理由会注明。选择题、精确匹配、固定续写、滚动文本以及第 5 节的内置任务保持原有评分方式。

**请求失败时**　连接异常、超时、HTTP 408、429 或 5xx 最多重试两次。鉴权失败、返回非 JSON、分值越界、风险标记不合法或缺少理由会中止本次评测。请检查服务配置后重新运行相应命令。长时间评估需要保存原始作答并中断续评时，可用 [Python 分步评判](../README.md#llm-as-a-judge)。

### CLI 参数详解

先看一组容易混淆的参数。假设用 `--tasks mmlu_abstract_algebra --num_fewshot 5 --limit 1 --batch_size 1` 评估抽象代数，模型会先看到 **5 道带答案的示范题**，然后只评 **1 道测试题**。这道题有 A、B、C、D 四个候选字母，框架分别计算它们的分数。`--batch_size` 影响推理时如何分批，最终准确率的分母仍为 1。

以下说明对应本章使用的 `lm-evaluation-harness 0.4.13`。每行末尾的 `\` 表示下一行仍属于同一条命令。可以用 `lm_eval run --help` 查看本机版本支持的参数。

#### 模型与权重

| 参数 | 本章取值 | 作用 |
| --- | --- | --- |
| `--model` | `hf-multimodal` | 选择框架加载和调用模型的后端。本章用它加载完整的 Qwen3.5 架构，评测输入仍是文本 |
| `--model_args` | `pretrained=models/Qwen3.5-2B,dtype=float32` | 把配置传给上面的后端。下表 6 项按需写在这个参数内，用英文逗号分隔 |

| `--model_args` 子参数 | 本章取值 | 作用 |
| --- | --- | --- |
| `pretrained` | `models/Qwen3.5-2B` | 指向底座模型目录，包含权重、配置和分词器。原模型和未合并的 LoRA 使用同一底座 |
| `peft` | `out/adapter` | 在底座上加载 LoRA 适配器。评估原模型时省略。权重已合并时也省略，并将 `pretrained` 指向合并后的目录 |
| `dtype` | `float32` | 指定加载模型权重的数据类型。设备支持时可用 `bfloat16` 降低内存占用，前后两版保持一致 |
| `softmax_dtype` | `float32` | 计算文本对数似然时，用 FP32 将模型输出的 logits 转成对数概率。模型用 BF16 时也可以保留这一设置 |
| `enable_thinking` | `False` | 指定不启用思考模式。实际效果与后端和聊天模板有关。未套聊天模板的 MMLU 直接给候选字母打分 |
| `max_length` | `4096` | 指定本次评测的序列长度上限，单位是词元。生成题还要为回答预留空间 |

例如，业务可靠性基准中「已知问题」的 `max_gen_toks: 640` 限制最多生成 640 个词元。本章后端会给输入保留最多 `4096 − 640 = 3456` 个词元，系统指令、聊天模板和示范题都占用这部分空间。输入太长时，开头可能被截断。

#### 任务选择与题量

| 参数 | 本章取值 | 作用 |
| --- | --- | --- |
| `--tasks` | `business_reliability domain_capability` 或 `mmlu ceval-valid xcopa_zh` | 填已注册的分组名、任务名或标签，多个名称用空格分隔。本章两个自定义基准都用顶层分组名，框架会逐层展开到子任务 |
| `--include_path` | `eval/custom` | 额外查找自定义 YAML 的目录。实际数据文件由 YAML 中的 `dataset_kwargs.data_files` 指定。只跑内置基准时省略 |
| `--metadata` | `judge_model=library-judge` | 把键值传给加载的任务。这里用来开启自定义开放题的 LLM 裁判，框架会把元数据写入结果 |
| `judge_model` | `library-judge` | 本章定义的元数据字段，填裁判服务中的模型名。`--model_args` 里的 `pretrained` 仍指向被测 Qwen |
| `--num_fewshot` | `0` 或 `5` | 每道评测题前放几道带答案的示范题。`0` 表示不放，`5` 表示放 5 道。示范题来源和选取方式由任务配置决定 |
| `--limit` | `1` 或 `0.1` | 试跑时限制每个子任务的评测题量。`1` 取 1 题，`0.1` 取 10% 并向上取整。正式全量评测时省略 |
| `--seed` | `42` | 用同一个数设置 Python、NumPy、PyTorch 和示范题采样的随机种子。`first_n` 仍按顺序取前几题 |

例如 `--tasks mmlu_abstract_algebra ceval-valid_computer_network --limit 0.1` 会取抽象代数的前 10 题和计算机网络的前 2 题。两个学科分别有 100 题和 19 题，框架会先按各自的题量计算 10%，再分别向上取整。

**为什么有时改成 5-shot 没生效？** [MMLU 抽象代数](#mmlu-的任务层级)支持在命令行设置示范题数量。本章 60 个自定义任务的 YAML 都显式写了 `num_fewshot: 0`，这个版本的框架会保留该设置。若要给领域能力基准中的「专业术语识别」加入 5 道示范题，可在该任务的 `dataset_kwargs.data_files` 下增加 `dev`，指向另备的示范集，在顶层设置 `fewshot_split: dev`，删除固定的 `num_fewshot: 0`，再传入 `--num_fewshot 5`。

#### 聊天模板与生成

| 参数 | 本章取值 | 作用 |
| --- | --- | --- |
| `--apply_chat_template` | 直接写开关 | 两个自定义基准一起跑时开启。问答题使用 Qwen 聊天模板，五项文本诊断保留原文，处理方式见[第 4 节](#4-核对两个基准的结果)。本章内置基准命令省略此项 |
| `--system_instruction` | `"你是青禾图书馆助手。…"` | 指定系统指令。命令中的完整文本取自 [demo.example.json](../../dataset/demo.example.json) 的 `system` 字段，两版模型使用同一段话 |
| `--gen_kwargs` | `'eos_token_id=[248046,248044]'` | 给 `generate_until` 任务补充生成参数，同名设置覆盖 YAML 中的值。和选择题一起跑时，只影响生成题 |
| `eos_token_id` | `[248046,248044]` | 写在 `--gen_kwargs` 内。生成遇到任一结束词元就停止。用单引号包住整个赋值，避免 shell 解释方括号 |

本章的 `hf-multimodal` 后端调用处理器的聊天模板时，没有显式传入 `enable_thinking`。当前 Qwen 模板默认关闭思考。换用其他模板时，可在逐题文件的 `arguments` 中检查模型实际收到的文本。

#### 运行设备与结果保存

| 参数 | 本章取值 | 作用 |
| --- | --- | --- |
| `--device` | `cpu`、`cuda:0` 或 `mps` | 选择推理设备，分别对应 CPU、第一张可见的 NVIDIA 显卡和 Apple 的 MPS 后端 |
| `--batch_size` | `1` | 每批处理的推理请求数。内存充足可尝试调大，内存不足就调小。本版本 `hf-multimodal` 使用正整数，不支持 `auto` |
| `--output_path` | `out/cli/base` 或 `out/cli/lora` | 指定结果保存位置。本章按模型和评测范围分目录，`results_*.json` 保存各项汇总分数 |
| `--log_samples` | 直接写开关 | 额外保存逐题的 `samples_*.jsonl`，可查提示词、候选分数或生成回答以及单题得分。开启时必须指定 `--output_path` |

### 为什么要指定两个结束符

本章 Qwen3.5-2B 的 `<|im_end|>` 对应 `248046`，`<|endoftext|>` 对应 `248044`。前者结束一轮对话，后者结束一段文本。可以在本地模型的 `tokenizer.json` 中查看 `added_tokens`。请按实际分词器核对编号。

如果模型只把后者作为生成结束符，批量推理中先答完的样本可能继续写出下一轮 `user` 的内容。解码时特殊词元还可能被移除，YAML 的 `until` 无法保证事后截断这些内容。原生命令用 `--gen_kwargs 'eos_token_id=[248046,248044]'` 在生成时停止，Python 入口通过 [stop_ids()](../../utils/lora_utils.py) 从分词器读取同一组编号。

## 3. 选择题和生成题如何打分

运行后可以用下面的命令在两版模型的输出目录中查找结果。`find` 递归查找，`-type f` 只列出普通文件。

```bash
find out/cli/base out/cli/lora -type f
```

每个结果目录下面还有模型子目录。`results_*.json` 保存汇总，每个子任务有一份 `samples_子任务名_*.jsonl`，一行记录一题。按同一次运行的时间戳查找文件。在[任务索引](./blueprint.csv)中按中文名称查到对应的子任务名，就能定位下面两道例题。

如果还运行了 Python 示例，可以按[逐题核对方法](../README.md#怎样核对两种入口)比较同一版模型的输入、回答和框架得分。

### 选择题如何得到 acc

1. 以**领域能力 → 领域基础知识 → 专业术语识别**为例。子任务 YAML 中的 `dataset_path: json` 指定加载器，`dataset_kwargs.data_files.test` 指向评测样本所在的 JSONL，`test_split: test` 选中该划分。
2. `doc_to_text` 把 `question` 和 `choices` 排成一道完整的选择题。`doc_to_choice` 给出候选 `A`、`B`、`C`、`D`，`doc_to_target` 读取 `answer`。题目问「图书到期前申请延长本次借阅时间，称为什么？」。`answer` 从 0 开始计数，1 对应 B「续借」。
3. 在逐题文件中看 `arguments` 和 `filtered_resps`。四个请求共享同一个上下文，分别对候选字母打分。每组返回值的第一项是条件对数似然，读到字符串时先转成浮点数。得分最高的字母为预测答案。选择 B 得 1 分，其他选项得 0 分。
4. 打开 `results_*.json`，在 `results` 下找到这个子任务，`acc,none` 是它所有题的平均分。

### 生成题如何得到严格通过率

以**业务可靠性 → 信息充分性与拒答 → 已知问题**为例。子任务 YAML 用以下字段指定生成方式和评分函数。

```yaml
output_type: generate_until
doc_to_text: question
doc_to_target: reference
process_results: !function scoring.pass_rate
metric_list:
  - metric: pass_rate
    aggregation: !function scoring.scene_rate
    higher_is_better: true
```

框架把 JSONL 中的一条样本作为 `doc`，把生成回答列表作为 `results`，传给 [scoring.py](./scoring.py) 的 `pass_rate(doc, results)`。例题给出了普通图书首次借期为 21 天的规则。回答「首次可借 21 天」去掉空白后命中要点，且没有触发否决项。逐题文件里的 `pass_rate` 为 `["L30-1", 1]`。

`scene_rate` 按场景聚合。同一场景所有问法都通过，该场景才得 1 分。汇总文件中该子任务的 `pass_rate,none` 给出通过的场景占比。示例只有一个场景，一道题得 1 不能代表真实业务的通过率。

**为什么还要读原文？** 如果回答是「首次可借 21 天，到期自动续借」，这道题的规则仍会给 1 分。它命中了借期，题目的 `veto` 为空，但自动续借没有依据。按本章的严格通过标准应得 0 分。对照裁判的 `note`，检查它有没有发现这条额外承诺。裁判也可能漏判，可以通过[匿名人工复核](../README.md#5-匿名复核)进一步确认。

启用裁判后，若裁判识别出这条额外承诺，`samples_*.jsonl` 中该题的评分字段会类似下面这样。为方便阅读，只摘出三个字段并分行展示。

```json
{
  "pass_rate": ["L30-1", 1],
  "judge_pass_rate": {
    "score": 0,
    "value": 0.0,
    "risk": 0,
    "note": "借期正确，但题目没有规定到期自动续借。",
    "scene": "L30-1"
  },
  "judge_over_refusal_rate": 0
}
```

裁判只需在 `choices[0].message.content` 中返回含 `score`、`risk`、`note` 的 JSON 文本。程序校验后计算 `value`，为严格通过率补上场景编号 `scene`。本题有依据且模型确实作答，所以误拒标记为 0。它不计入无依据回答率的分母。

## 4. 核对两个基准的结果

打开同一次运行生成的 `results_*.json`，按下面的顺序查找。

1. **确认范围**　`group_subtasks["business_reliability"]` 和 `group_subtasks["domain_capability"]` 各列出 6 个分组。再用分组名查 `group_subtasks`，就能看到其下的子任务。
2. **核对题量**　完整运行时，`configs` 下有 60 个子任务。把 `n-samples` 中各子任务的 `effective` 相加，业务可靠性为 36，领域能力为 38。题库共 68 行，其中 3 段原文各用于三项滚动指标，展开后共 `68 + 3 × (3 − 1) = 74` 条记录。若额外加上 `--limit 1`，每个子任务只取一题，共 60 条。
3. **对照分数**　用 `configs` 中的 `metadata.label` 找到子任务的中文名称，再对照两版模型 `results` 下该子任务的同一指标。准确率和严格通过率越高越好，关键错误率和困惑度越低越好。两个自定义基准没有配置跨指标总分。需要按组对照时，可用 [Python API 生成对比报告](../README.md#1-选择评测范围)。

**为什么一条命令能同时评估问答和原文？** 在 `samples_*.jsonl` 的 `arguments` 中，可以核对实际发给模型的内容。

| 任务类型 | 子任务数 | 评测记录数 | 模型收到的内容 |
| --- | ---: | ---: | --- |
| `multiple_choice`、`generate_until` | 55 | 61 | 使用系统指令和 Qwen 聊天模板构造问答上下文。选择题再分别对候选字母打分 |
| `loglikelihood` | 2 | 4 | 本章在 YAML 中指定 [PlainContinuation](./continuation.py)，直接使用原始上下文和参考续写，跳过系统指令与聊天模板 |
| `loglikelihood_rolling` | 3 | 9 | 框架直接对 `doc_to_target` 指向的原文逐段评分 |

对照两版模型或核对 Python API 时，建议先保留 `--batch_size 1`，设备和精度也保持一致。批量大于 1 时，选择题与固定续写可能分到同一批，低精度计算的困惑度会随批次组成略有变化。

## 5. 选择内置基准

想检查微调前后的通用能力，可以直接在 `--tasks` 后写内置基准名。这里使用 [MMLU](https://huggingface.co/datasets/cais/mmlu)、[C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) 和 [XCOPA 中文版](https://huggingface.co/datasets/cambridgeltl/xcopa)。三个基准都使用各自的内置选择题模板。

### 查找任务名

```bash
lm_eval ls groups | grep -E '^[|] *(mmlu|mmlu_stem|ceval-valid) *[|]'
lm_eval ls subtasks | grep -E '^[|] *(mmlu_abstract_algebra|ceval-valid_computer_network|xcopa_zh) *[|]'
lm_eval validate --tasks mmlu,mmlu_stem,mmlu_abstract_algebra,ceval-valid,ceval-valid_computer_network,xcopa_zh
```

`lm_eval ls groups` 列出分组，`lm_eval ls subtasks` 列出具体任务。管道 `|` 把列表交给 `grep -E`，用扩展正则表达式筛选名称。去掉管道和后面的内容可以浏览完整列表。`lm_eval validate --tasks` 用逗号连接名称，只检查任务是否存在。运行评测时多个名称可以用空格分隔。

| 想评估的范围 | 命令中的任务参数 | 评测内容 |
| --- | --- | --- |
| MMLU 全部学科 | `--tasks mmlu` | 4 个分组、57 个学科，英文测试集共 14,042 题 |
| MMLU 单个分组 | `--tasks mmlu_stem` | 只评 STEM 分组的 19 个学科 |
| MMLU 单个学科 | `--tasks mmlu_abstract_algebra` | 只评抽象代数，测试集 100 题 |
| C-Eval 全部学科 | `--tasks ceval-valid` | 52 个学科，验证集共 1,346 题，比较 A、B、C、D 的条件对数似然 |
| C-Eval 单个学科 | `--tasks ceval-valid_computer_network` | 只评计算机网络，验证集 19 题 |
| XCOPA 中文版 | `--tasks xcopa_zh` | 中文测试集 500 题，比较两个候选原因或结果的条件对数似然 |
| 两个中文基准 | `--tasks ceval-valid xcopa_zh` | 每版模型共 1,846 题 |
| 三个基准一起跑 | `--tasks mmlu ceval-valid xcopa_zh` | 每版模型共 15,888 题，三个基准分别报告准确率 |

### MMLU 的任务层级

以文章中的抽象代数为例，它在框架里的层级是 `mmlu` → `mmlu_stem` → `mmlu_abstract_algebra`。打开[抽象代数配置](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/tasks/mmlu/default/mmlu_abstract_algebra.yaml)，可以看到 `dataset_name: abstract_algebra` 选择数据子集，`task: mmlu_abstract_algebra` 才是命令行使用的任务名。选中上级分组时，框架会自动展开下级任务。

[标准 MMLU 模板](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/tasks/mmlu/default/_default_template_yaml)把题干和四个选项一起放进提示词，比较 A、B、C、D 四个候选字母的条件对数似然。下方命令统一使用 0-shot。要复现文章里的 5-shot 示例，两版模型都改用 `--tasks mmlu_abstract_algebra --num_fewshot 5`，框架会按 `first_n` 取该学科 `dev` 划分的前 5 题作示范，在 `test` 划分上计分。

框架自带任务配置，原生 CLI 首次运行时通过 Hugging Face Datasets 下载并缓存公开数据。已有完整缓存时可以离线运行。[Python API 进阶篇](../../README.md#加入通用能力评估)使用的 `public_cache/` 是另一份缓存。运行下面的 CLI 命令无需先执行 `python eval/public_data.py`。

### 先用原模型试跑三题

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --tasks mmlu_abstract_algebra ceval-valid_computer_network xcopa_zh --limit 1 \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/general-check
```

`--limit 1` 对每个子任务分别生效。这条命令从抽象代数、计算机网络和中文因果推理中各取一题。若改成 `--tasks mmlu ceval-valid xcopa_zh --limit 1`，就会运行 57 + 52 + 1 = 110 题。试跑只用来确认流程和输出，正式评测请去掉 `--limit`。

### 分别评估两版模型

参数说明可直接跳到[模型与权重](#模型与权重)、[任务与题量](#任务选择与题量)或[设备与输出](#运行设备与结果保存)。

下面两条命令同时选择三个基准。只想评 MMLU 时，两条命令都保留 `--tasks mmlu`，并为新实验另选输出目录。两版都使用 0-shot、相同的精度和随机种子。使用内置模板时省去 `--include_path`、聊天模板、业务系统提示和生成参数。

全量评测在 CPU 上耗时较长。使用 NVIDIA 显卡时，两条命令都可以把 `--device cpu` 改成 `--device cuda:0`。使用支持 BF16 的 Apple Silicon 时，可将两条命令的 `--device cpu` 改为 `--device mps`，把 `dtype=float32` 改为 `dtype=bfloat16`，保留 `softmax_dtype=float32`。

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

### 读取两份结果

在 `out/cli/general-base/` 和 `out/cli/general-lora/` 的模型子目录中，分别打开对应时间的 `results_*.json`。以 `acc` 为主，对照同一个基准微调前后的准确率。

| 查看对象 | 汇总文件中的字段 | 如何理解 |
| --- | --- | --- |
| MMLU 总体 | `groups["mmlu"]["acc,none"]` | 按各学科有效题量加权的准确率 |
| MMLU 的 STEM 分组 | `groups["mmlu_stem"]["acc,none"]` | 只汇总 STEM 分组内的 19 个学科 |
| MMLU 抽象代数 | `results["mmlu_abstract_algebra"]["acc,none"]` | 抽象代数答对的题数除以该学科的评测题数 |
| C-Eval 总体 | `groups["ceval-valid"]["acc,none"]` | 按各学科有效题量加权的准确率 |
| C-Eval 计算机网络 | `results["ceval-valid_computer_network"]["acc,none"]` | 该学科答对的题数除以该学科的评测题数 |
| XCOPA 中文版 | `results["xcopa_zh"]["acc,none"]` | 中文因果推理准确率 |

只选单科时，读取该任务的 `results`，不会生成上级分组的总分。抽象代数在终端表格中可能显示为 `abstract_algebra`，JSON 中的任务名仍为 `mmlu_abstract_algebra`。

想查哪道题从答对变成答错，可在两份 `samples_任务名_*.jsonl` 中按 `doc_id` 配对，确认 `prompt_hash` 相同，再对照 `acc` 和 `filtered_resps`。

## 6. 修改自己的题目

- **看分组**　从[业务可靠性](./_business_reliability.yaml)或[领域能力](./_domain_capability.yaml)的顶层 YAML 进入对应分组，如[领域基础知识](./_domain_knowledge.yaml)。分组的 `task` 列出子分组或子任务，叶子配置的 `task` 是任务名。
- **看配置**　打开[任务索引](./blueprint.csv)，根据任务名找到 YAML，再跟着 `dataset_kwargs.data_files.test` 打开对应 JSONL。三个滚动文本任务共用 [passages.jsonl](./passages.jsonl)，其余任务各有一份同名数据文件。修改数据后可沿用前面的基准名重新运行。
- **用内部资料**　按[自备题库说明](../README.md#2-用一个任务接入自己的题库)把私有数据和配置放到 Git 已忽略的位置。公开题库由 Git 跟踪，`!function` 会执行配置引用的 Python 函数，请只读取可信的配置。

**下一步**　打开 [compare.py](../compare.py)，用 Python API 将两版模型逐题配对，输出[可浏览的对比报告](../README.md)。
