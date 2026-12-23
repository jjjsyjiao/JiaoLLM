# 第三章 · 微调实战

《LLM 三个训练阶段的原理与实战》配套源码。在[第二章预训练](../第二章%20预训练/README.md)得到的模型上，分别进行**全量监督微调（Full SFT）**和 **LoRA 微调**，再打包成 Hugging Face 格式，在网页里比较回答。

本章使用 MiniMind 教学模型：隐藏维度 512、8 层、词表大小 6,400，基座约 25.83M 参数。仓库包含模型、分词器、训练脚本、转换脚本、网页，以及可直接使用的预训练权重 [out/pretrain_512.pth](./out/pretrain_512.pth)（约 55.55 MiB）；训练数据另行下载，微调权重、日志与导出目录在本地生成。

**两条路线都从 `out/pretrain_512.pth` 出发。LoRA 不需要先跑全量微调，也不默认加载 `full_sft_512.pth`。** 已有同结构的预训练权重，可以直接开始本章；已有微调产物，可以跳到[打包模型](#6-打包-hugging-face-模型)。

**微调样本数据下载参考地址：https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files 迷你版全参数微调数据sft_t2t_mini.jsonl和LoRA微调数据lora_medical.jsonl，下载后，放入dataset文件夹内，迷你版全参数微调数据文件重命名为sft_512_mini.jsonl**

## 1. 先看清楚微调在做什么

预训练让模型学习文本中“下一个 token 是什么”。监督微调仍然做下一个 token 预测，但训练材料换成了对话：给定用户问题，让模型学会生成示范回答。

本章的数据处理流程见 [dataset/lm_dataset.py](./dataset/lm_dataset.py)：

1. 将对话交给本地 tokenizer 的 `apply_chat_template`，拼成带角色标记的文本。
2. 编码、截断或补齐；将序列错开一位，得到输入 `X` 和目标 `Y`。
3. 用 `loss_mask` 标记助手回答及结束标记附近的监督位置；用户输入只作为上下文。
4. 对有效位置的交叉熵求平均，再反向传播、更新参数。

`max_seq_len` 的单位是 **token**。问题过长、回答被截断时，有效监督内容会减少；准备自己的数据时，应检查模板和截断后的监督位置。

| 对比项 | 全量微调 | 本章 LoRA 微调 |
| --- | --- | --- |
| 起点 | 预训练权重 | 同一份预训练权重 |
| 更新哪些参数 | 基座全部可训练参数 | 新增的低秩矩阵 A、B；基座冻结 |
| 优化器 | AdamW | 仅管理 LoRA 参数的 AdamW |
| 默认训练数据 | 通用对话 | 医疗问答 |
| 保存什么 | 完整模型权重 | adapter 权重，需要配合原基座 |
| 默认输出 | `out/full_sft_512.pth` | `out/lora/lora_medical_512.pth` |

### 本章的 LoRA 实现

[model/model_lora.py](./model/model_lora.py) 把线性层的计算改成：

```text
原线性层：y = W x
加入 LoRA：y = W x + B(Ax)
合并推理：W_merged = W + B @ A
```

W 冻结，A 用小随机数初始化，B 从全零开始，因此刚插入 LoRA 时不会改变基座的输出。默认 rank 为 8，本实现没有额外的 `alpha / rank` 缩放。

代码只对权重为方阵的 `nn.Linear` 注入 LoRA。对于本章默认结构，对应 8 层中的 `q_proj`、`o_proj`，共 16 处、**131,072 个可训练参数**，约占加入 LoRA 后总参数的 **0.50%**。它不是对所有线性层都做适配，也不是 PEFT 格式的 adapter。

## 2. 项目结构与环境

```text
第三章 微调/
├── README.md
├── requirements.txt
├── MiniMind-LICENSE.txt
├── dataset/
│   ├── lm_dataset.py              # 对话模板、X/Y 与 loss_mask
│   └── example.jsonl              # 少量格式示例，用于检查流程
├── model/
│   ├── model_minimind.py          # 模型结构与 HF 接口
│   ├── model_lora.py              # 注入、保存和加载 LoRA
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── trainer/
│   ├── train_full_sft.py          # AdamW 全量微调
│   ├── train_lora.py              # LoRA 微调
│   ├── training_logger.py        # 可选实验日志
│   └── train_full_sft_muon.py     # Muon 实验草稿，见文末说明
├── convert_to_hf.py               # 完整权重导出、LoRA 合并及校验
├── scripts/
│   ├── web_demo.py
│   └── web_demo.css
└── out/
    └── pretrain_512.pth           # 仓库附带的预训练底座，其余训练产物留在本地
```

使用 **Python 3.11 或更新版本**。以下命令适用于 macOS / Linux；除全量微调明确要求进入 `trainer/` 外，均在**本章目录（本 README 所在目录）**执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

NVIDIA 用户先按 [PyTorch 官网](https://pytorch.org/get-started/locally/)安装匹配驱动的 CUDA 版本，再安装其余依赖。`requirements.txt` 固定了本项目验证过的 Transformers、Streamlit 版本；已有满足要求的环境可以复用。

LoRA 和网页自动按 CUDA → MPS → CPU 选择设备。训练也可以显式指定：

| 环境 | LoRA 参数 |
| --- | --- |
| NVIDIA GPU，支持 BF16 | `--device cuda:0 --dtype bfloat16` |
| NVIDIA GPU，使用 FP16 | `--device cuda:0 --dtype float16` |
| 支持 BF16 的 Apple Silicon / macOS / PyTorch | `--device mps --dtype bfloat16` |
| CPU 检查流程 | `--device cpu --dtype float32 --batch_size 2` |

设备或精度不受支持时，按实际环境调整。CPU 可以跑通流程，完整数据训练的耗时会明显增加。

## 3. 准备同一份预训练底座

本章已附带可直接使用的 [out/pretrain_512.pth](./out/pretrain_512.pth)，下载完整仓库后无需再复制或预训练。全量微调和 LoRA 默认都以它为底座。

如果希望使用自己在第二章训练的结果，请确认模型结构和 tokenizer 相同，再用下面的命令替换；已有权重会被覆盖：

```bash
mkdir -p out
cp "../第二章 预训练/out/pretrain_512.pth" out/pretrain_512.pth
```

训练与转换支持直接保存的 `state_dict`，也支持模型权重位于 `checkpoint["model"]` 的 checkpoint。加载时严格检查参数名和形状。不要仅凭“MiniMind”这个名称替换为其他版本的权重；Q/K 归一化、层数、维度或词表不同都会影响兼容性。

`out/` 中只发布这一份预训练底座。全量微调、LoRA adapter 和 HF 模型包需要按后续步骤生成；训练脚本不会自动下载缺失的基座。`model/` 里的是模型代码和 tokenizer，预训练参数在 `out/pretrain_512.pth` 中。

## 4. 准备对话数据

每行是一个完整 JSON 对象，不能把同一条样本拆到多行：

```json
{"conversations":[{"role":"user","content":"请用一句话解释什么是微调。"},{"role":"assistant","content":"微调是在已有模型上，用特定任务的数据继续训练，让它更适合完成这个任务。"}]}
```

`content` 使用字符串。每条样本可先有一条 `system`，之后按 `user`、`assistant` 严格交替，并以 `assistant` 结束；不要连续放入两条助手消息。数据处理保留显式的 `role`，旧数据缺少角色时才按 user / assistant 交替补齐。当前模板没有完整的工具调用渲染能力，工具调用样本需要先筛除。

### LoRA 医疗问答

数据来源：[MiniMind 数据集中的 lora_medical.jsonl](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/312afb4f76391145c6902f765bb51691c09a12f5/lora_medical.jsonl)。下载约 34 MB，保存为 `dataset/lora_medical.jsonl`：

```bash
curl -fL --retry 3 \
  "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/lora_medical.jsonl" \
  -o dataset/lora_medical.jsonl
```

本地实测版本含 25,276 条一问一答。这里用它观察任务数据如何影响回答，不把训练后的模型作为医疗建议来源。

### 全量微调的通用对话

可下载 [sft_t2t_mini.jsonl](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t_mini.jsonl)，约 1.74 GB。上游文件包含工具调用；下面保留普通文本对话，并写成训练脚本默认使用的文件名：

```bash
curl -fL --retry 3 \
  "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/312afb4f76391145c6902f765bb51691c09a12f5/sft_t2t_mini.jsonl" \
  -o dataset/sft_t2t_mini.jsonl

python - <<'PY'
import json

kept = 0
with open("dataset/sft_t2t_mini.jsonl", encoding="utf-8") as src, \
     open("dataset/sft_512_mini.jsonl", "w", encoding="utf-8") as dst:
    for line in src:
        sample = json.loads(line)
        turns = sample["conversations"]
        supported = all(
            t.get("role") in {"system", "user", "assistant"}
            and isinstance(t.get("content"), str)
            and not t.get("tool_calls") and not t.get("tools")
            for t in turns
        )
        dialogue = turns[1:] if turns and turns[0].get("role") == "system" else turns
        ordered = bool(dialogue) and len(dialogue) % 2 == 0 and all(
            t.get("role") == ("user" if i % 2 == 0 else "assistant")
            for i, t in enumerate(dialogue)
        )
        if supported and ordered and any(t.get("role") == "assistant" and t["content"].strip() for t in turns):
            dst.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1
print(f"保留 {kept:,} 条普通文本对话")
PY
```

筛选会重写 `dataset/sft_512_mini.jsonl`；已有自己整理好的数据时，直接通过 `--data_path` 指定它。数据加载器会把整个 JSONL 读入内存，内存较小时先用小数据集检查流程。数据的使用范围以[上游数据说明](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/312afb4f76391145c6902f765bb51691c09a12f5/README.md)为准。

## 5. 选择一条路线开始训练

### 路线 A：全量监督微调

从本章目录进入 **`trainer/`**。以下是单张 NVIDIA GPU 的示例，沿用脚本的默认学习率：

```bash
cd trainer
python train_full_sft.py \
  --device cuda:0 --dtype float16 \
  --epochs 2 --batch_size 16 --learning_rate 5e-7 \
  --max_seq_len 512 --accumulation_steps 1 --num_workers 0 \
  --data_path ../dataset/sft_512_mini.jsonl \
  --out_dir ../out --log_interval 10 --save_interval 100
cd ..
```

脚本从 `--out_dir` 读取 `pretrain_512.pth`，并向同一目录写入 `full_sft_512.pth`。每隔 `save_interval` 个 batch 和每轮最后一个 batch 都会保存，覆盖同名产物；预训练文件不被覆盖。全量脚本的相对路径以 `trainer/` 为起点。

CPU 流程检查可以把设备与精度改为 `--device cpu --dtype float32`，并把数据改成 `../dataset/example.jsonl`、`--batch_size 2 --epochs 1`。示例数据仅用于确认代码能运行。

### 路线 B：从预训练权重开始 LoRA 微调

在**本章目录**执行。以下为本次 Apple M4 实测配置；其他设备按前面的设备表替换参数：

```bash
python trainer/train_lora.py \
  --base_checkpoint out/pretrain_512.pth \
  --data_path dataset/lora_medical.jsonl \
  --out_dir out --lora_name lora_medical \
  --device mps --dtype bfloat16 \
  --epochs 2 --batch_size 32 --learning_rate 1e-4 \
  --max_seq_len 512 --accumulation_steps 1 --num_workers 0 \
  --log_interval 10 --save_interval 100
```

产物：

- `out/lora/lora_medical_512.pth`：只包含 LoRA 的 A、B 矩阵。
- `out/lora/lora_medical_512.json`：本次参数和基座路径，便于核对合并时使用的底座。

LoRA 每隔指定 batch 数、以及每轮最后一个 batch 保存。显存不足时先降低 `batch_size`；若提高 `accumulation_steps`，有效 batch size 约为两者乘积。修改 `lora_name` 可以保留不同实验的结果。

小数据流程检查可使用 `--data_path dataset/example.jsonl --batch_size 2 --epochs 1 --lora_name lora_smoke`，避免覆盖正式 adapter。

本章主线按**单设备**运行。LoRA 脚本的 DDP 分支尚未完整接入梯度同步，请不要用 `torchrun` 启动它。当前保存的是模型/adapter 权重，不含完整优化器与随机状态，不提供严格断点续训。

## 6. 打包 Hugging Face 模型

回到**本章目录**。转换使用 CPU；按已有产物执行对应命令，不必三个都运行。

```bash
# 预训练基线
python convert_to_hf.py \
  --checkpoint out/pretrain_512.pth \
  --save-dir minimind-pretrain-512

# 全量微调结果
python convert_to_hf.py \
  --checkpoint out/full_sft_512.pth \
  --save-dir minimind-full-sft-512

# 同一份预训练底座 + LoRA adapter
python convert_to_hf.py \
  --checkpoint out/pretrain_512.pth \
  --lora-path out/lora/lora_medical_512.pth \
  --save-dir minimind-lora-medical-512
```

**合并时必须使用训练该 adapter 时的同一份底座。** 不要把 adapter 当作完整模型传给 `--checkpoint`，也不要在预训练底座上训练后改用全量微调底座合并。

[convert_to_hf.py](./convert_to_hf.py) 会检查 adapter 的参数名、形状和数值，再执行 `W += B @ A`。导出前比较“基座 + adapter”与“合并模型”的 logits，导出后重新加载 HF 模型再次比较 logits。出现一致性通过的提示后，模型包才算验证完成。

HF 目录包含 `model.safetensors`、模型代码、配置、tokenizer 和聊天模板；迁移时复制**整个目录**。转换器目前按 512 维、8 层 Dense 模型构建；自行修改结构后，也要相应修改转换配置。

## 7. 在网页里看效果

从**本章目录**启动：

```bash
python -m streamlit run scripts/web_demo.py \
  --server.address 127.0.0.1 --server.port 8501 \
  --server.headless true --browser.gatherUsageStats false
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。网页只列出已打包的目录：

| 界面名称 | 本章目录下的模型包 |
| --- | --- |
| LoRA 医疗微调 | `minimind-lora-medical-512/` |
| 预训练模型 | `minimind-pretrain-512/` |
| 全量微调模型 | `minimind-full-sft-512/` |

LoRA 包存在时默认选中它。切换模型会清空旧对话，避免把上一模型的回答误认为新模型的结果。网页按 CUDA → MPS → CPU 选择设备，支持流式生成、历史轮数、生成长度和抑制重复。

替换或重新导出同名模型包后，停止并重启网页服务，以免继续使用缓存中的旧模型。端口被占用时换用 `--server.port 8502`，并打开相同端口的地址。本地推理不需要 API Key；网页 API 模式另需安装 `openai` 并配置服务地址。

## 8. 本次实测与如何比较

下面记录的是一次已经完成的 LoRA 实验，不是训练速度或模型质量承诺：

| 项目 | 实测配置 / 结果 |
| --- | --- |
| 底座 | `pretrain_512.pth`，512 维、8 层 |
| 数据 | 医疗问答 25,276 条 |
| 训练 | 2 轮，batch 32，序列长度 512，共 1,580 次更新 |
| 设备 | Apple M4、16 GB 内存，MPS + BF16 |
| 环境 | Python 3.13.18、PyTorch 2.15.0、Transformers 5.27.0、Streamlit 1.68.0 |
| 耗时 | 约 63 分钟 |
| 训练 loss | 首次记录 4.324，最后记录 2.320，末 10 次记录均值 2.2962 |
| 验证 | LoRA 合并、HF 重载 logits 一致性校验和网页实际生成通过 |

学习率沿用脚本的余弦公式：参数 `--learning_rate 1e-4` 对应的实际起始值是 `1.1e-4`，逐渐降至约 `1e-5`。

实测回答更完整，但仍有重复、跑题、语义不准确和不遵守“一句话”要求的情况。训练 loss 下降不等于问答质量已经合格。

对照时固定一组问题、历史轮数和生成长度，分别观察相关性、正确性、重复与格式遵循。网页使用随机采样，同一问题的回答会变化。全量微调与医疗 LoRA 的训练数据、学习率和更新参数量不同，这个网页对照不能直接证明某种微调方法更优；严谨比较还需要相同任务条件和独立测试集。

## 9. 常见问题与扩展

| 现象 | 检查方式 |
| --- | --- |
| 找不到 `pretrain_512.pth` | 检查是否下载了完整仓库，也可单独下载本章 `out/pretrain_512.pth`；使用自己的同结构底座时，LoRA 可显式指定 `--base_checkpoint` |
| 全量训练找不到 tokenizer / 数据 | 在 `trainer/` 中运行全量脚本，检查 `../model`、`../dataset` 路径 |
| 权重缺键、多键或尺寸不匹配 | 核对模型结构、Q/K 归一化和 tokenizer，不要通过放宽加载检查掩盖版本不一致 |
| GPU 不可用或 BF16 报错 | 检查 PyTorch 后端和硬件支持，使用合适的设备与精度参数 |
| 网页没有可选模型 | 先运行转换脚本，检查上述目录里是否存在 `config.json` 和完整权重 |
| 写入 Hugging Face 缓存失败 | 为命令设置可写目录，如 `HF_MODULES_CACHE="$PWD/out/hf_modules"` |

日志扩展：LoRA 支持可选 `--use_wandb`；全量脚本通过 `training_logger.py` 支持 `--use_wandb` 或 `--use_swanlab`，两者互斥，需要时再安装对应包。默认训练只输出终端日志。

`trainer/train_full_sft_muon.py` 保留为优化器扩展阅读，当前目录尚未包含它需要的 `trainer/muon.py`，默认权重与数据路径也不同。它不是本 README 的可运行主线，不能直接作为 AdamW 命令的替代入口。

## 代码来源

模型、数据处理与 LoRA 教学实现改编自 [MiniMind](https://github.com/jingyaogong/minimind)，保留 [Apache 2.0 许可文本](./MiniMind-LICENSE.txt)，补充中文注释、权重兼容处理、合并校验和网页对照。数据来源与使用条件见上游数据集说明。

[返回项目首页](../README.md) · [上一章：预训练](../第二章%20预训练/README.md)
