# 基础实战 · 用 lm_eval 命令行分别评估两版 Qwen

[第四章与环境准备](../../README.md#环境准备) · [60 个任务索引](./blueprint.csv) · [评分函数](./scoring.py) · [进阶实战 · Python API](../README.md)

所有命令都从仓库的 `第四章 模型评估/` 目录执行。先准备环境和 Qwen3.5-2B 底座。第二条命令还需要[同一底座训练的 LoRA](../../README.md#准备-lora-适配器)。

`eval/custom/` 已包含完整的 YAML、JSONL 和 `scoring.py`。原生 `lm_eval` 可以直接读取。先用两道题理解评测过程。

| 任务 | 配置 | 样本 | 观察重点 |
| --- | --- | --- | --- |
| 领域能力 · 专业术语识别 | [qa_01.yaml](./qa_01.yaml) | [qa_01.jsonl](./qa_01.jsonl) | 比较四个候选字母的条件对数似然，按准确率计分 |
| 业务可靠性 · 已知问题 | [qa_30.yaml](./qa_30.yaml) | [qa_30.jsonl](./qa_30.jsonl) | 根据明确规则回答借期，用自定义函数检查必要要点和否决项 |

## 1. 评估原模型

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks qa_01 qa_30 \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/base
```

## 2. 评估微调后的模型

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks qa_01 qa_30 \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/lora
```

两条命令的差别只有 `peft=out/adapter` 和结果目录。两次都用 `hf-multimodal` 加载完整的 Qwen3.5 架构。本章 LoRA 的目标层在 `model.language_model.layers` 下，直接挂到裁掉这层前缀的纯文本模型可能报 `NoMatchingPeftModuleError`。评测只输入文本，处理器仍会加载 `torchvision`。

如果你已合并 LoRA，把 `pretrained` 指向合并后的模型目录，去掉 `peft`，避免重复挂载。使用 NVIDIA 显卡时两条命令都可以把 `--device cpu` 改成 `--device cuda:0`。默认示例使用 CPU 和 FP32，便于核对两种入口的输出。

### 参数与本地文件如何对应

| 参数 | 含义 |
| --- | --- |
| `--model`、`--model_args` | 指定框架后端、底座、可选适配器、计算精度和上下文长度。`enable_thinking=False` 关闭思考 |
| `--include_path eval/custom` | 在此目录查找 YAML，路径相对当前工作目录 |
| `--tasks qa_01 qa_30` | 选择 YAML 中注册的两个 `task`。也可以指定标签或分组 |
| `--apply_chat_template` | 使用 Qwen 的聊天模板。系统指令取自[公开示例](../../dataset/demo.example.json)的 `system` 字段 |
| `--gen_kwargs` | 把本章 Qwen 的对话结束符和文本结束符同时传给 `generate()`，让同一批次里的每条回答在各自结束时停止 |
| `--num_fewshot 0`、`--seed 42` | 不加入示范，固定随机种子。生成题的贪心解码和停止词写在 YAML 中 |
| `--log_samples`、`--output_path` | 在指定目录下保存框架汇总和逐题记录。每版模型使用独立目录 |

### 为什么要指定两个结束符

本章 Qwen3.5-2B 的 `<|im_end|>` 对应 `248046`，`<|endoftext|>` 对应 `248044`。前者结束一轮对话，后者结束一段文本。可以在本地模型的 `tokenizer.json` 中查看 `added_tokens`。请按实际分词器核对编号。

如果模型只把后者作为生成结束符，批量推理中先答完的样本可能继续写出下一轮 `user` 的内容。解码时特殊词元还可能被移除，YAML 的 `until` 无法保证事后截断这些内容。原生命令用 `--gen_kwargs 'eos_token_id=[248046,248044]'` 在生成时停止，Python 入口通过 [stop_ids()](../../utils/lora_utils.py) 从分词器读取同一组编号。

## 3. 沿着一道题看评分

运行后可以用下面的命令定位结果文件。

```bash
find out/cli/base out/cli/lora -type f
```

每个结果目录下面还有模型子目录。`results_*.json` 保存汇总，`samples_qa_01_*.jsonl` 和 `samples_qa_30_*.jsonl` 每行记录一题。每次运行有独立时间戳。模型路径以 `./` 开头时，子目录名可能以点开头，`find` 也能列出它。

如果还运行了 Python 示例，可以按[逐题核对方法](../README.md#怎样核对两种入口)比较同一版模型的输入、回答和框架得分。

### 选择题如何得到 acc

1. [qa_01.yaml](./qa_01.yaml) 中的 `dataset_path: json` 指定加载器。`dataset_kwargs.data_files.test` 指向 `eval/custom/qa_01.jsonl`，`test_split: test` 选中该划分。
2. `doc_to_text` 把 `question` 和 `choices` 排成一道完整的选择题。`doc_to_choice` 给出候选 `A`、`B`、`C`、`D`，`doc_to_target` 读取 `answer`。题目问「图书到期前申请延长本次借阅时间，称为什么？」。`answer` 从 0 开始计数，1 对应 B「续借」。
3. 在逐题文件中看 `arguments` 和 `filtered_resps`。四个请求共享同一个上下文，分别对候选字母打分。每组返回值的第一项是条件对数似然，读到字符串时先转成浮点数。得分最高的字母为预测答案。选择 B 得 1 分，其他选项得 0 分。
4. `results_*.json` 中的 `results.qa_01["acc,none"]` 是该任务所有题的平均分。

### 生成题如何得到严格通过率

[qa_30.yaml](./qa_30.yaml) 中的关键字段如下。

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

框架把 [qa_30.jsonl](./qa_30.jsonl) 的样本作为 `doc`，把生成回答列表作为 `results`，传给 [scoring.py](./scoring.py) 的 `pass_rate(doc, results)`。例题给出了普通图书首次借期为 21 天的规则。回答「首次可借 21 天」去掉空白后命中要点，且没有触发否决项。逐题文件里的 `pass_rate` 为 `["L30-1", 1]`。

`scene_rate` 按场景聚合。同一场景所有问法都通过，该场景才得 1 分。`results.qa_30["pass_rate,none"]` 给出通过的场景占比。示例只有一个场景，一道题得 1 不能代表真实业务的通过率。

**为什么还要读原文？** 如果回答是「首次可借 21 天，到期自动续借」，这道题的规则仍会给 1 分。它命中了借期，题目的 `veto` 为空，但自动续借没有依据。进阶篇会演示如何[匿名复核](../README.md#5-匿名复核)这类回答，并区分主分与误拒率。

## 4. 扩展到全部 60 个任务

问答要使用聊天模板，固定续写和滚动文本直接给原文打分。CLI 的模板开关作用于一次运行的所有任务，因此按 `tag` 把这两类输入分开。每版模型分别执行下列两批即可。

| 任务名或标签 | 范围 | 聊天模板 |
| --- | --- | --- |
| `ch4_qa` | 55 个问答任务，共 61 条输入 | 开启，带业务系统指令 |
| `ch4_text` | `qa_05`、`qa_26` 至 `qa_29`，共 13 条输入 | 关闭，省略系统指令 |
| `business_reliability` | 业务可靠性全部 31 项 | 开启 |
| `domain_document` | 领域文档理解 5 项 | 开启 |

**问答批次**　使用 `--tasks ch4_qa` 同时运行领域和可靠性问答。原模型、LoRA 分别执行下面的命令。完整生成用时更长，可以先完成前面的两道示例题。

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks ch4_qa \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/base-qa
```

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks ch4_qa \
  --apply_chat_template --gen_kwargs 'eos_token_id=[248046,248044]' \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/lora-qa
```

**文本批次**　分别执行原模型与 LoRA 的命令。

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks ch4_text \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/base-text
```

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path eval/custom --tasks ch4_text \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/lora-text
```

[领域能力](./_domain_capability.yaml)里包含问答和文本两种输入，直接给整个基准套同一聊天模板会影响诊断结果。[进阶篇](../README.md)会根据 `output_type` 自动分批，可以在一次 Python 调用中选择两个完整基准。

## 5. 修改自己的题目

- **看配置**　打开[任务索引](./blueprint.csv)，根据任务名找到 YAML，再跟着 `data_files.test` 打开对应 JSONL。`qa_26`、`qa_27`、`qa_28` 共用 [passages.jsonl](./passages.jsonl)，其余任务各有一份同名数据文件。修改数据后重新运行即可。
- **看分组**　从 [_domain_capability.yaml](./_domain_capability.yaml) 进入 [_domain_knowledge.yaml](./_domain_knowledge.yaml)，再打开 [qa_01.yaml](./qa_01.yaml)。分组的 `task` 列出子分组或子任务，叶子配置的 `task` 是任务名。
- **用内部资料**　按[自备题库说明](../README.md#2-用一个任务接入自己的题库)把私有数据和配置放到 Git 已忽略的位置。公开题库由 Git 跟踪，`!function` 会执行配置引用的 Python 函数，请只读取可信的配置。

**下一步**　打开 [compare.py](../compare.py)，用 Python API 将两版模型逐题配对，输出[可浏览的对比报告](../README.md)。
