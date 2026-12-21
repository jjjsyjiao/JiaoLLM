# 第二章 · 预训练实战

《LLM 三个训练阶段的原理与实战》配套源码。默认模型为 **512 维、8 层**。

按下面的步骤完成训练、模型打包和网页演示。单卡与 DDP 训练选择一种即可；已有 `out/pretrain_512.pth` 时，可以安装环境后直接打包。

代码改编自 [MiniMind](https://github.com/jingyaogong/minimind)，保留 [Apache 2.0 许可](./MiniMind-LICENSE.txt)。训练数据和模型权重不包含在源码仓库中。

预训练数据下载地址：https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/pretrain_t2t_mini.jsonl?view=false
下载后，放入dataset文件夹内，文件重命名为pretrain_hq.jsonl

**整个章节保姆级教学文档请查看：LLM训练原理与实战-预训练.pdf**

## 1. 环境安装

使用 Python 3.11 或更新版本，在**本章目录（本 README 所在目录）**执行。以下命令适用于 macOS / Linux，已有虚拟环境可直接激活使用。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

NVIDIA 用户先按 [PyTorch 官网](https://pytorch.org/get-started/locally/)安装适配驱动的 CUDA 版本，再安装本章依赖：

```bash
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU 数:', torch.cuda.device_count())"
```

CUDA 训练需要显示 `CUDA: True`。DDP 和 `torchrun` 已包含在 PyTorch 中，无需额外安装。

**可选：SwanLab 日志。** 默认只输出终端日志。需要在线记录时执行：

```bash
python -m pip install swanlab==0.10.7
export SWANLAB_API_KEY="你的 API Key"
export SWANLAB_MODE=online
```

然后在训练命令末尾加 `--use_swanlab`。密钥从环境变量读取，不要写入源码；离线记录设置 `export SWANLAB_MODE=offline`，无需密钥，日志位于输出目录的 `swanlog/`。

## 2. 单卡训练

下载 [pretrain_hq.jsonl（约 1.6 GB）](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/6b952cc50427c84eac543d0b38a8066208433847/pretrain_hq.jsonl)，放到 `dataset/`。也可以使用自己的 JSONL 文本，每行格式为 `{"text": "训练文本"}`。保留 `model/` 中的模型代码和分词器文件。

从本章目录进入 **`trainer/`**，下面以单张 NVIDIA GPU 训练 10 轮为例：

```bash
cd trainer
python train_pretrain.py \
  --device cuda:0 \
  --dtype float16 \
  --epochs 10 \
  --batch_size 32 \
  --accumulation_steps 8 \
  --max_seq_len 512 \
  --num_workers 0 \
  --data_path ../dataset/pretrain_hq.jsonl \
  --out_dir ../out \
  --save_interval 100
```

显存不足时减小 `--batch_size`。CPU 体验可将设备和精度改为 `--device cpu --dtype float32`，速度会较慢。

权重保存到 `out/pretrain_512.pth`，每次覆盖同名文件。当前脚本仅按 `save_interval` 保存，训练结束时没有额外保存；使用小数据集时，保存间隔不要超过每轮批次数。单卡和 DDP 都遵循这一规则。

## 3. DDP 多卡训练

适用于 **Linux + NVIDIA GPU + CUDA/NCCL**。同样在 **`trainer/`** 目录执行，以下使用两张 GPU：

```bash
export CUDA_VISIBLE_DEVICES=0,1
torchrun --nproc_per_node=2 train_pretrain.py \
  --dtype float16 \
  --epochs 10 \
  --batch_size 16 \
  --accumulation_steps 8 \
  --max_seq_len 512 \
  --num_workers 0 \
  --data_path ../dataset/pretrain_hq.jsonl \
  --out_dir ../out \
  --save_interval 100
```

`--nproc_per_node` 填使用的 GPU 数，不能超过可见卡数，无需再加 `--ddp`。`batch_size` 是每卡批大小，上例的全局 batch size 为 `16 × 8 × 2 = 256`。

只有 `rank 0` 记录训练日志并保存一份权重。使用 SwanLab 时，在启动 `torchrun` 的终端配置环境变量并追加 `--use_swanlab` 即可。训练结束后，按下一步直接打包，无需合并权重。

## 4. 打包 Hugging Face 模型

从 `trainer/` 返回**本章根目录**执行：

```bash
cd ..
python convert_to_hf.py
```

默认将 `out/pretrain_512.pth` 导出到 `pretrain_512/`，包含权重、模型配置、模型代码和分词器，迁移时复制整个目录。转换使用 CPU，不需要 NVIDIA 显卡。

要换权重文件，修改 `convert_to_hf.py` 末尾的输入路径；训练时若改了模型维度或层数，也要同步修改其中的 `MiniMindConfig`。

**如果输入是完整 checkpoint**（权重在 `checkpoint["model"]` 中），且来自自己的可信训练过程，将读取权重的那一行替换为：

```python
with torch.serialization.safe_globals([MiniMindConfig]):
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
state_dict = checkpoint_data.get("model", checkpoint_data)
```

本章训练默认保存纯权重，直接运行转换脚本即可。

## 5. 运行 Web 演示

从**本章根目录**进入 `scripts/`，启动网页：

```bash
cd scripts
python -m streamlit run web_demo.py --server.address 127.0.0.1 --server.port 8501
```

在本机浏览器打开 [http://localhost:8501](http://localhost:8501)，侧栏选择“本地模型” → `pretrain_512`，在输入框发送文本。

脚本从 `../pretrain_512` 加载模型，必须在 `scripts/` 目录启动。CUDA 可用时使用 GPU，否则使用 CPU；替换模型后，按 `Ctrl+C` 停止服务并重新启动。

模型只经过预训练，可能出现重复、续写或不遵循指令的情况，后续通过微调改善。
