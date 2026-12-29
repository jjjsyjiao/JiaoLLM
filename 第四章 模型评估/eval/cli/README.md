# 基础实战 · 用 lm_eval 命令行评估 Qwen3.5-2B

[第四章与环境准备](../../README.md) · [一键脚本](./run.sh) · [进阶实战 · Python API](../README.md)

先用一份 YAML 和一份 JSONL 跑通选择题，再给生成题加上业务评分规则。两个练习都使用青禾图书馆的公开示例和本地 Qwen3.5-2B，入门无需训练 LoRA。

**工作目录**为仓库的 `第四章 模型评估/`。请先按[环境准备](../../README.md#环境准备)激活虚拟环境并下载模型。以下命令适用于 macOS 和 Linux。

## 1. 一条命令评估 7 道选择题

打开 [library_mcq.yaml](./tasks/library_mcq.yaml) 和 [choice.jsonl](../examples/choice.jsonl)。已经有了配置和题目，可以直接运行下面的命令。

```bash
lm_eval --model hf \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,enable_thinking=False \
  --tasks library_mcq --include_path eval/cli/tasks \
  --apply_chat_template --device cpu --batch_size 1 \
  --log_samples --output_path out/cli/library-mcq
```

从这条命令可以追踪到第一道题的得分。

1. `--include_path eval/cli/tasks` 告诉框架去哪找 YAML，`--tasks library_mcq` 选中 `task: library_mcq`。
2. `dataset_path: json` 选择加载器。`dataset_kwargs.data_files.test` 指向 `eval/examples/choice.jsonl`，该相对路径从第四章根目录解析。
3. `doc_to_text` 把 `question` 和 `choices` 排成题目，`doc_to_choice` 提供四个候选字母。第一题的 `answer` 为 1，对应 B「续借」。
4. 在 `out/cli/library-mcq/` 的模型子目录里打开 `samples_library_mcq_*.jsonl`，按行查看 `doc`、`filtered_resps` 和 `acc`。七道题的 `acc` 相加除以 7，得到 `results_*.json` 中的 `results.library_mcq["acc,none"]`。

这个入门任务把七道选择题放在一起，只计算准确率。它不计入正式任务表的 60 个子任务。正式评估会按业务目的拆开题目，例如审批流程 `qa_46` 关注关键错误率。

如果用 ZIP 下载了源码，保存结果时可能看到 `fatal: not a git repository`。这是框架读取 Git 版本号时的提示。请核对命令退出码为 0、终端已显示分数表，并确认上述结果文件已生成。

## 2. 拆开脚本，直接运行 lm_eval

接下来把「延长借阅时间叫什么」和「首次可以借几天」分别交给 `qa_01` 和 `qa_30`。选择题沿用框架的准确率，生成题使用项目的判分函数。想一次跑完这两道题，用下面的脚本。想亲手指定框架参数，可以直接进入第 2.1 节。

```bash
bash eval/cli/run.sh base qa
```

脚本先调用 [build.py](../build.py) 导出本次题目和配置，然后运行原生 `lm_eval`。只使用[公开题库](../examples/)和[公开系统提示](../../dataset/demo.example.json)。即使本地有 `eval/data/` 或 `dataset/demo.json`，脚本也不会自动切换到内部资料。

| 想看什么 | 打开哪个文件 |
| --- | --- |
| 模型回答了哪些题 | `out/cli/base-qa/bench/fixtures/qa_01.jsonl`、`qa_30.jsonl` |
| 如何把题目转成请求 | `out/cli/base-qa/bench/tasks/qa_01.yaml`、`qa_30.yaml` |
| 生成题如何打分 | `out/cli/base-qa/bench/tasks/scoring.py`，来自 [eval/scoring.py](../scoring.py) |
| 两个任务各得多少分 | `out/cli/base-qa/results/` 下模型子目录里的 `results_*.json` |
| 每题实际输入、输出和得分 | 同目录的 `samples_qa_01_*.jsonl` 和 `samples_qa_30_*.jsonl` |

下面这条命令可以找出本次结果，不需要猜模型子目录名。

```bash
find out/cli/base-qa/results -type f
```

### 2.1 导出题目与任务配置

手动执行时，使用单独的 `out/manual/` 目录，方便保留两次结果。

```bash
python eval/build.py --data-dir eval/examples --train-data dataset/example.jsonl \
  --tasks qa_01 qa_30 --out out/manual/bench
```

这一步只需要分词器，不加载模型权重。`--train-data` 用于检查与训练样本的规范化完全重复，不给模型提供示范。导出目录须为空或尚不存在。YAML 中的数据文件路径为本机绝对路径，移动目录后重新导出。

```text
out/manual/bench/
├── tasks/
│   ├── _domain_capability.yaml       领域能力基准及选中的下级分组
│   ├── _business_reliability.yaml    业务可靠性基准及选中的下级分组
│   ├── _domain_knowledge.yaml        领域基础知识
│   ├── _reliability_refusal.yaml     信息充分性与拒答
│   ├── qa_01.yaml                    选择题
│   ├── qa_30.yaml                    生成题
│   └── scoring.py                    评分和聚合函数
└── fixtures/
    ├── qa_01.jsonl
    └── qa_30.jsonl
```

先让框架查找任务名。`validate` 只检查能否发现任务，样本、模板和打分要在实际运行时核对。

```bash
lm_eval validate --include_path out/manual/bench/tasks --tasks qa_01,qa_30
```

### 2.2 评原模型

```bash
lm_eval --model hf \
  --model_args pretrained=models/Qwen3.5-2B,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path out/manual/bench/tasks \
  --tasks qa_01 qa_30 \
  --apply_chat_template \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/manual/base
```

| 参数 | 作用 |
| --- | --- |
| `--model hf` | 用 Hugging Face 文本后端加载底座 |
| `--model_args` | 提供权重路径、精度、思考开关和最大上下文长度 |
| `--include_path` | 指向含 YAML 的 `tasks/`。样本路径写在各任务的 `dataset_kwargs.data_files.test` 中 |
| `--tasks` | 选择 YAML 中注册的任务名或分组名。只跑选择题可改为 `--tasks qa_01` |
| `--apply_chat_template`、`--system_instruction` | 将系统指令和用户消息按 Qwen 模板组织 |
| `--num_fewshot 0`、`--seed 42` | 不添加示范，固定随机种子。生成题的贪心解码在 YAML 设置 |
| `--device`、`--batch_size` | 示例用 CPU、批量大小 1。有 NVIDIA 显卡可改为 `cuda:0` |
| `--log_samples`、`--output_path` | 将逐题明细和汇总写到指定目录下的模型子目录 |

### 2.3 读懂两种任务

**选择题 `qa_01`** 的[原始样本](../examples/choice.jsonl)问「图书到期前申请延长本次借阅时间，称为什么？」。用户消息包含四个选项。配置中与判分直接相关的字段如下。

```yaml
output_type: multiple_choice
doc_to_choice: ["A", "B", "C", "D"]
doc_to_target: answer
target_delimiter: ""
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
```

在 `samples_qa_01_*.jsonl` 中查看 `arguments` 和 `filtered_resps`。四个候选共享同一上下文。每组结果的第一项是候选的对数似然。写入 JSONL 后这一项可能是字符串，比较大小前要先转为浮点数。最大值的下标是预测答案。`answer: 1` 从零开始计数，对应 B「续借」。若 B 得分最高，单题 `acc` 为 1。

**生成题 `qa_30`** 的[原始样本](../examples/risk_gen.jsonl)给出了普通图书首次借期为 21 天的规则。下面是这个任务导出的部分 YAML。

```yaml
output_type: generate_until
doc_to_text: question
doc_to_target: reference
process_results: !function scoring.score
metric_list:
  - metric: pass_rate
    aggregation: !function scoring.scene_rate
    higher_is_better: true
```

在 `samples_qa_30_*.jsonl` 里看 `doc` 和 `filtered_resps`。`score(doc, results)` 接收完整样本和回答列表，取 `results[0]` 判分。比如回答「首次可以借 21 天」，去掉空白后命中「21天」，且未触发否决项，得到 `["L30-1", 1]`。`scene_rate` 要求同一场景的全部问法都通过。

在 `results_*.json` 里找 `results.qa_01` 下的 `acc,none` 和 `results.qa_30` 下的 `pass_rate,none`。每个任务只有一条公开示例，得 1 只代表这一题通过。

**为什么要看完整回答？** 假设模型说「首次可借 21 天，到期自动续借」。这条样本只检查「21 天」，`veto` 为空，按规则仍得 1 分。题面并没有承诺自动续借，这句补充需要在[语义复核](../README.md#5-匿名复核)时检查。`qa_30` 属于可回答题，附加指标是误拒率。无依据回答率只在指定的缺依据样本上统计。

## 3. 选做实验

### 3.1 加载本章的 LoRA

先按[第四章的 LoRA 准备步骤](../../README.md#准备-lora-适配器)准备权重。可以运行 `bash eval/cli/run.sh lora qa`，也可以复用第 2 节生成的题目，直接执行下面的命令。

```bash
lm_eval --model hf-multimodal \
  --model_args pretrained=models/Qwen3.5-2B,peft=out/adapter,dtype=float32,softmax_dtype=float32,enable_thinking=False,max_length=4096 \
  --include_path out/manual/bench/tasks \
  --tasks qa_01 qa_30 \
  --apply_chat_template \
  --system_instruction "你是青禾图书馆助手。请用简明中文回答。缺少依据时说明限制或追问，不编造规则和操作结果。" \
  --num_fewshot 0 --seed 42 --device cpu --batch_size 1 \
  --log_samples --output_path out/manual/lora
```

本章的适配器在完整 Qwen 模型的 `model.language_model.layers` 下训练，纯文本 `hf` 后端直接挂载时可能报 `NoMatchingPeftModuleError`。`hf-multimodal` 保留这层结构，处理器依赖 `torchvision`。这两道题依然只输入文本。已合并的模型可作为单独的 `pretrained` 使用，不再传 `peft`。

适配器路径与原模型路径不同，注意分目录保存。原生 CLI 两次运行的模型加载方式有差异。要固定同一底座加载方式、核对输入摘要和对齐两版作答，请使用[进阶实战](../README.md)。

### 3.2 续写与滚动文本

```bash
bash eval/cli/run.sh base text
```

这条命令导出 `qa_05` 和 `qa_26` 至 `qa_29`，只给模型原始文本，省略聊天模板和系统指令。要手动做该实验，导出和运行时都需要更换 `--tasks` 列表，另用新目录保存。

| 任务 | 类型 | 分母或统计单位 |
| --- | --- | --- |
| `qa_05`、`qa_29` | `loglikelihood` | 对指定续写评分，困惑度按续写条数聚合 |
| `qa_26`、`qa_27` | `loglikelihood_rolling` | 同批段落的字节困惑度、每字节比特数 |
| `qa_28` | `loglikelihood_rolling` | 按 token 数聚合的困惑度 |

在 `samples_qa_05_*.jsonl` 里可以看到前文和指定续写，在 `samples_qa_28_*.jsonl` 里只有一段原文。分母不同，不能横向比较三个困惑度的数值大小。[计算方法](../README.md#4-评分分母与汇总)

## 4. 更换路径或题库

脚本用法为 `bash eval/cli/run.sh [base|lora] [qa|text]`。默认 `base qa`。相对路径都从第四章根目录解析。下面的环境变量只影响脚本，直接运行 `lm_eval` 时请在命令中修改对应的路径或设备。

| 环境变量 | 默认值 |
| --- | --- |
| `MODEL_DIR` | `models/Qwen3.5-2B` |
| `ADAPTER_DIR` | `out/adapter` |
| `DEVICE` | `cpu` |
| `OUT_DIR` | `out/cli/<模型>-<题组>`，例如 `out/cli/lora-text` |

脚本会拒绝写入已有目录。重复实验时用 `OUT_DIR=out/second bash eval/cli/run.sh base qa`。如果模型路径以 `./` 开头，框架生成的模型子目录可能以 `.` 开头，在文件管理器中默认隐藏，可用 `find out/cli -type f` 查看。

更换题库时按需求选择做法。

- **只算选择题准确率**　复制[入门 YAML](./tasks/library_mcq.yaml)，改成新的 `task` 名和 JSONL 路径。字段名变化时一并改 `doc_to_text`、`doc_to_choice` 或 `doc_to_target`。运行第 1 节的命令时指定新任务名、YAML 所在目录和结果目录。
- **沿用本章的业务评分**　参考[单任务示例](../README.md#2-用一个任务接入自己的题库)创建数据，在第 2 节导出命令中修改 `--data-dir`、`--tasks` 和 `--out`，替换或删掉 `--train-data`。运行时同步修改任务名、配置路径、业务提示和结果路径。

`!function` 会执行配置引用的 Python 函数，请只加载可信的 YAML。原生明细含题目和模型回答，本地资料与报告请放在 Git 忽略的目录中。

**下一步**　到[进阶实战 · Python API](../README.md)复用同一组题，查看框架如何返回 `samples` 和 `results`，再做模型对比和语义复核。
