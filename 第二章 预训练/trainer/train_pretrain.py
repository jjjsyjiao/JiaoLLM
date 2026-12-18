# 导入 os 模块，用于读取环境变量、拼路径和建目录。
import os
# 导入 sys 模块，用于调整 Python 搜索模块的路径。
import sys
# 给直接启动的脚本指定包名 trainer。
__package__ = "trainer"
# dirname(__file__) 得到脚本目录，join(..., '..') 指向项目根目录，abspath 转为绝对路径。
# append 将这个路径加到 sys.path，原地修改列表并返回 None，便于后续导入 model、dataset 和 trainer。
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 导入 argparse 模块，用于定义和解析命令行参数。
import argparse
# 导入 time 模块，用于统计每轮已经用时。
import time
# 导入 math 模块，学习率公式用到 pi 和 cos。
import math
# 导入 warnings 模块，用于配置警告的显示方式。
import warnings
# 导入 PyTorch，提供张量、随机种子和自动微分等功能。
import torch
# 导入分布式训练接口，别名 dist，用于初始化进程组并查询进程编号。
import torch.distributed as dist
# 导入 optim 和 nn，分别提供 AdamW 优化器和交叉熵等模块。
from torch import optim, nn
# 导入 DDP 包装器，每个进程维护一份模型，反传时同步梯度。
from torch.nn.parallel import DistributedDataParallel
# 导入 DataLoader 和 DistributedSampler，分别负责组批和按进程分配样本。
from torch.utils.data import DataLoader, DistributedSampler
# 导入 nullcontext，CPU 分支用它提供一个空的 with 上下文。
from contextlib import nullcontext
# 导入 AutoTokenizer，用于从本地 tokenizer 文件加载分词器。
from transformers import AutoTokenizer
# 导入模型配置类 MiniMindConfig 和因果语言模型类 MiniMindForCausalLM。
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
# 导入预训练数据集类，负责把 JSONL 文本变成 X、Y 和损失掩码。
from dataset.lm_dataset import PretrainDataset
# 导入日志参数注册及运行初始化函数，供 SwanLab 或 W&B 使用。
from trainer.training_logger import add_logging_args, init_training_logger

# 将 Python warnings 的匹配操作设为 ignore。它修改警告过滤规则，返回 None。
warnings.filterwarnings('ignore')


# 接收一条待输出的 content，通常是字符串。函数只负责打印，隐式返回 None。
def Logger(content):
    # 单进程直接打印。DDP 下 get_rank() 返回全局进程编号，只有 rank 0 打印。
    if not ddp or dist.get_rank() == 0:
        # 将 content 写到标准输出。print() 返回 None。
        print(content)


# 余弦退火：输入当前全局批次序号、总批次数和基础学习率，返回这一步的学习率 float。
def get_lr(current_step, total_steps, lr):
    # 将训练进度映射为余弦曲线。math.cos 的输入是弧度（0度对应0弧度，90度对应π/2弧度，180度对应π弧度，360度对应2π弧度），输出介于 -1 和 1。
    # 弧度=弧长/半径
    # math.radians接收的是角度
    # math.pi ：圆周率 π ；cos（0）= 1，cos（π）= -1
    # 这里进度为 0 时返回 1.1 × lr，随进度趋向 0.1 × lr。
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))


# 执行一轮预训练。epoch 是从 0 开始的轮号，tracker 是日志运行对象或 None。
# 模型、优化器、数据加载器等由下面的 main 初始化。函数通过梯度更新模型，隐式返回 None。
def train_epoch(epoch, tracker):
    # 创建 CrossEntropyLoss 对象：PyTorch 的交叉熵损失函数
    # reduction='none' 保留每个位置的损失，不对每个位置的损失做汇总（不取平均、不求和），而是原样返回每个预测位置的损失值。供后续按掩码求平均。默认是 'mean'，会返回一个标量（所有位置损失的平均值）。'sum' 求和
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    # time.time() 返回当前时间戳（秒，float），这里记录本轮开始时刻。
    start_time = time.time()
    # 遍历 DataLoader。enumerate 返回从 0 开始的批次编号和该批数据。
    # 设实际批大小为 B，T=max_seq_len-1，三张量均为 [B,T]，dtype 是 torch.long。
    # 每条样本的 X 取 tokens[:-1]，Y 取 tokens[1:]，所以 X 的每个位置对应下一个 token 的目标 ID。
    # loss_mask 标记哪些目标参与损失。短跑配置 batch_size=4、max_seq_len=256 时，满批为 [4,255]。
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        # 把输入 token ID 张量 X 送到 args.device。to() 返回目标设备上的张量，设备相同可复用原张量。
        X = X.to(args.device)
        # 把目标 token ID 张量 Y 送到同一设备。返回张量仍是 [B,T]。
        Y = Y.to(args.device)
        # 把 0/1 损失掩码也送到同一设备，返回 [B,T]。1 表示 Y 的该位置有有效目标。
        loss_mask = loss_mask.to(args.device)

        # get_lr 依次接收全局批次编号、全程批次数和基础 LR，返回当前批次的学习率。
        # epoch * iter_per_epoch + step = 当前处在第几步
        # args.epochs * iter_per_epoch = 总步数
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        # 遍历优化器的参数组。每个 param_group 是一个包含参数及其超参数的字典。
        for param_group in optimizer.param_groups:
            # 原地改写本组学习率，后续 optimizer.step() 使用该值。
            param_group['lr'] = lr

        # 进入前向计算的精度上下文。CPU 用空上下文，CUDA 用 AMP autocast。
        with ctx:
            # model(X) 调用模型前向，只传入 token ID 张量 [B,T]，返回 CausalLMOutputWithPast 对象。
            # res.logits 为 [B,T,V]，V 是词表大小 6400，满批示例为 [4,255,6400]。res.aux_loss 是辅助损失。
            # 返回对象还带有 last_hidden_state [B,T,hidden_size] 和 past_key_values。本次 use_cache 默认为 False。
            # loss_mask 在下面计算损失时使用，模型内部负责因果遮挡。
            res = model(X)
            # .view():不复制数据的前提下重塑张量形状，元素总数必须不变；-1 是占位符，让 PyTorch 自动推断该维大小
            # 按位置算下一 token 的交叉熵。loss_fct 接收下一行的词表分数和目标 ID，返回 [B*T] 的损失。
            loss = loss_fct(
                # res.logits.size(-1) 取最后一维 V。view(-1,V) 将 batch 和序列维合并，返回 [B*T,V]。
                # 预测的每个token的下一个token中，所有词元的概率
                res.logits.view(-1, res.logits.size(-1)),
                # 把 Y 展平为 [B*T]，作为每个位置的正确 token ID。
                # 正确词元
                Y.view(-1)
            # Y.size() 返回Y的形状 [B,T]。把逐 token 损失恢复成这个形状，以便逐元素乘掩码。
            ).view(Y.size())
            # 掩码为 0 的损失清零。两个 sum() 分别返回损失总和与有效目标数，商是标量张量。
            # 公式要求 loss_mask.sum() 大于 0。
            # loss：有效位置的平均损失
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            # 加上模型返回的辅助损失。本次 Dense 模型的 aux_loss 为 0，MoE 时它可包含专家负载均衡损失。
            loss += res.aux_loss
            # 将每个小批次的 loss 除以梯度累积步数，返回缩放后的标量张量，避免累积时梯度随批次数成倍放大。
            loss = loss / args.accumulation_steps

        # scaler.scale(loss)：反传前把 loss 乘一个很大的缩放因子（scale），让梯度也同比放大，避免下溢；更新前再除回去。
        # Scaler 关闭时返回原 loss。
        # backward：算出放大后的梯度；模型所有 requires_grad=True 的参数，其 .grad 里存的就是放大后的梯度。多次backward()的梯度会累加
        scaler.scale(loss).backward()

        # step 从 0 起算。每凑满 accumulation_steps 个小批次才进入参数更新，轮末没有额外的补更新分支。
        if (step + 1) % args.accumulation_steps == 0:
            # unscale_(optimizer) 原地还原该优化器的梯度尺度，便于按真实梯度大小裁剪。返回 None，禁用时为空操作。
            scaler.unscale_(optimizer)
            # 按 grad_clip 给出的总范数上限原地裁剪所有参数梯度。返回裁剪前的总范数张量，这里只使用其副作用。
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # 通过 Scaler 调用 AdamW 更新模型参数。启用 Scaler 时，梯度非有限可跳过更新。
            # 返回优化器的 step 结果。本脚本未传 closure，因此正常情况下为 None。
            scaler.step(optimizer)
            # 让 Scaler 根据这次检查结果调整后续的缩放因子。返回 None，禁用时为空操作。
            scaler.update()

            # 清空本次累积的梯度。set_to_none=True 将 .grad 设为 None。这样下一次 backward() 会新建张量，省内存，也避免“0 梯度”和“没梯度”混淆
            optimizer.zero_grad(set_to_none=True)

        # 每隔 log_interval 个小批次记录一次，本轮 step=0 也会记录。
        if step % args.log_interval == 0:
            # 用当前时间戳减去本轮起点，得到本轮已耗时（秒，float）。
            spend_time = time.time() - start_time
            # 将下一行构造的字符串传给 Logger，主进程输出，返回 None。
            Logger(
                # format() 将下面七个参数填入占位符，返回日志字符串。loss 保留三位小数，LR 保留十二位。
                'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} epoch_Time:{}min:'.format(
                    # 轮号加 1，使日志从第 1 轮显示。
                    epoch + 1,
                    # 显示配置里的总轮数。
                    args.epochs,
                    # 显示当前轮内的小批次编号，从 0 开始。
                    step,
                    # 显示当前轮本进程的总批次数。
                    iter_per_epoch,
                    # item() 把单元素张量转成 Python 数字，再乘回累积步数，显示本批未除以累积步数的 loss。
                    loss.item() * args.accumulation_steps,
                    # 从优化器最后一个参数组读出当前 LR。这里所有组在本批开始时设成同一个值。
                    optimizer.param_groups[-1]['lr'],
                    # 按每批平均耗时估计整轮用时，再减去已经过的整分钟数，作为约略剩余分钟数。
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60))

            # 仅在已创建日志运行时上报。分布式训练中，初始化函数只给主进程返回运行对象。
            if tracker is not None:
                # tracker.log 接收指标字典和全局小批次编号，将数据交给 SwanLab 或 W&B 记录，返回 None。
                tracker.log(
                    # 提交当前小批次的标量 loss，乘回梯度累积除数以还原日志中的尺度。
                    {"loss": loss.item() * args.accumulation_steps,
                     # 记录优化器当前学习率。
                     "lr": optimizer.param_groups[-1]['lr'],
                     # 记录按已处理批次估算的本轮剩余分钟数，与终端日志口径相同。
                     "epoch_Time": spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60},
                    # step 参数是跨轮连续编号。它数的是小批次，只有累积步数为 1 时才与每次更新一一对应。
                    step=epoch * iter_per_epoch + step,
                )

        # 按本轮批次编号触发保存。单进程保存一次，DDP 仅 rank 0 写盘。
        # 例如本次短跑每轮 24 批，save_interval=24，因此每轮末触发一次。
        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            # eval() 将模块切到评估模式并返回模块自身。这里随后取权重保存。
            model.eval()
            # 根据模型配置产生文件名后缀。MoE 用 _moe，Dense 用空字符串。
            moe_path = '_moe' if lm_config.use_moe else ''
            # 生成保存路径字符串。相同配置的后续保存会覆盖同名文件。
            ckp = f'{args.save_dir}/pretrain_{lm_config.hidden_size}{moe_path}.pth'

            # isinstance 返回 bool，判断当前 model 是否为 DDP 包装器。
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                # 通过 .module 取内部模型。state_dict() 返回参数和持久缓冲区的字典，使用内部模型的键名。
                state_dict = model.module.state_dict()
            else:
                # 普通模型直接调用自己的 state_dict()，返回参数和持久缓冲区的字典。
                state_dict = model.state_dict()

            # 生成新字典。每个 v.half() 返回 FP16 张量，训练中的模型参数仍保持原 dtype。
            state_dict = {k: v.half() for k, v in state_dict.items()}  # 半精度保存

            # torch.save 把半精度权重字典写到 ckp，返回 None。文件用于加载模型权重，完整续训状态需另外记录。
            torch.save(state_dict, ckp)

            model.train()


# 接收 MiniMindConfig，创建随机初始化的预训练模型并加载本地 tokenizer。返回二元组 (model, tokenizer)。
def init_model(lm_config):
    # from_pretrained 以相对当前工作目录的 ../model/ 为输入，自动识别并加载对应的词表和配置后返回 tokenizer 对象。
    # 配置文件：tokenizer_config.json(文件中"tokenizer_class": "PreTrainedTokenizerFast"是 Hugging Face 的通用快速分词器基类)
    #                               tokenizer_class：LlamaTokenizer 基于 SentencePiece 的慢速分词器
    #                               tokenizer_class：BertTokenizer 基于 WordPiece 的慢速分词器
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    # 按 lm_config 构造因果语言模型，再用 .to(args.device) 把参数和缓冲区移到指定设备，返回模型自身。
    model = MiniMindForCausalLM(lm_config).to(args.device)
    # parameters() 返回参数迭代器。只统计 requires_grad=True 的张量，numel() 为其元素数；sum 求和后按百万显示。
    Logger(f'LLM可训练总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    # 把模型和 tokenizer 交回 main，分别用于前向计算和构造 Dataset。
    return model, tokenizer


# 初始化 CUDA 分布式进程，信息来自 torchrun 环境变量。通过全局变量交付设备设置，隐式返回 None。
def init_distributed_mode():
    # 如果 ddp 为 False 则提前退出，裸 return 返回 None。
    if not ddp: return
    # 声明下面对 ddp_local_rank 和 DEVICE 的赋值要修改模块级变量。
    global ddp_local_rank, DEVICE

    # 使用 NCCL 初始化进程组。默认 env:// 读取 torchrun 提供的通信配置，初始化成功返回 None。
    dist.init_process_group(backend="nccl")
    # 读取 RANK 并转成 int，表示该进程在所有节点中的全局编号。此局部变量后续未被读取。
    ddp_rank = int(os.environ["RANK"])
    # 读取 LOCAL_RANK 并转成 int，表示该进程在本机上的编号，用它选择 GPU。
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    # 读取 WORLD_SIZE，得到参与训练的进程总数。此局部变量后续未被读取。
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    # 按本机进程编号生成设备名，例如 cuda:1。
    DEVICE = f"cuda:{ddp_local_rank}"
    # 把当前进程的默认 CUDA 设备切到 DEVICE，返回 None。
    torch.cuda.set_device(DEVICE)


# 多卡启动示例（在 trainer/ 目录执行）：torchrun --nproc_per_node=2 train_pretrain.py
# 直接运行脚本或由 torchrun 启动时，__name__ 等于 '__main__'，进入训练入口。导入本模块时跳过这个训练块。
if __name__ == "__main__":
    # 创建命令行参数解析器，description 是 --help 里的描述。构造后得到 ArgumentParser 对象。
    # 下面的 add_argument 调用各自注册一个选项并返回 Action 对象，脚本忽略这些对象。
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    # --out_dir 是权重输出目录，字符串。默认 ../out 相对启动目录，通常从 trainer/ 启动。
    parser.add_argument("--out_dir", type=str, default="../out")
    # --epochs 是训练轮数，整数。默认把本阶段数据遍历 10 轮。
    parser.add_argument("--epochs", type=int, default=1)
    # --batch_size 是每个进程每个小批次的样本数，整数，默认 32。
    parser.add_argument("--batch_size", type=int, default=32)
    # --learning_rate 是 AdamW 和余弦调度的基础学习率，浮点数，默认 0.0005。
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    # cuda.is_available() 返回 bool。可用时默认设备名 cuda:0，否则是 cpu，也可传 --device 覆盖。
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    # --dtype 是精度设定字符串，默认 bfloat16。本脚本用它决定是否请求 GradScaler，autocast 的 dtype 由下面的调用决定。
    parser.add_argument("--dtype", type=str, default="bfloat16")
    # 传入 parser，原地注册互斥的 --use_wandb 与 --use_swanlab，返回 None。
    add_logging_args(parser)
    # --wandb_project 是 W&B 项目名。SwanLab 项目名由日志模块的配置决定。
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain")
    # --num_workers 是每个 DataLoader 的数据读取子进程数。0 表示在训练进程中加载。
    parser.add_argument("--num_workers", type=int, default=1)
    # --ddp 是布尔开关，传入时解析为 True。当前脚本实际根据 RANK 环境变量启用 DDP。
    parser.add_argument("--ddp", action="store_true")
    # --accumulation_steps 是多少个小批次合成一次优化器更新，默认 8。
    parser.add_argument("--accumulation_steps", type=int, default=8)
    # --grad_clip 是反传后总梯度范数的上限，浮点数，默认 1.0。
    parser.add_argument("--grad_clip", type=float, default=1.0)
    # --warmup_iters 预留热身步数参数，默认 0。当前 get_lr 直接用余弦公式。
    parser.add_argument("--warmup_iters", type=int, default=0)
    # --log_interval 是每隔几个轮内小批次记录一次，默认 100。
    parser.add_argument("--log_interval", type=int, default=100)
    # --save_interval 是每隔几个轮内小批次保存一次，默认 100。
    parser.add_argument("--save_interval", type=int, default=100)
    # --local_rank 解析本机 rank，默认 -1。实际选卡读取 torchrun 的 LOCAL_RANK 环境变量。
    parser.add_argument('--local_rank', type=int, default=-1)
    # --hidden_size 是模型隐藏宽度，
    parser.add_argument('--hidden_size', default=512, type=int)
    # --num_hidden_layers 是 Transformer block 的层数
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    # --max_seq_len 是分词后每条训练样本补齐或截断到的上限，默认 512。错位切片后 X/Y 各少一个位置。
    parser.add_argument('--max_seq_len', default=512, type=int)
    # --use_moe 选择 Dense 或 MoE，缺省是 False。这里用 Python bool() 解析，命令行非空字符串 'False' 也会变成 True。
    parser.add_argument('--use_moe', default=False, type=bool)
    # --data_path 是预训练 JSONL 文件路径。默认 ../dataset/pretrain_hq.jsonl，短跑可指定子集文件。
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="续训 checkpoint 路径，不传则从头训练")
    # 调用 parse_args() 读取命令行并转换类型，得到 argparse.Namespace，通过 args.参数名取值。
    args = parser.parse_args()

    # 把维度数、层数和 MoE 开关传入 MiniMindConfig，返回模型配置对象，其他字段走类默认值。
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=args.use_moe)
    # os.path.join 这里只有一个参数，返回 args.out_dir 原来的路径字符串，用作保存目录。
    args.save_dir = os.path.join(args.out_dir)
    # 递归创建保存目录。exist_ok=True 允许目录已存在，返回 None。
    os.makedirs(args.save_dir, exist_ok=True)
    # 再次确保 out_dir 存在。此处与 save_dir 指向同一路径，返回 None。
    os.makedirs(args.out_dir, exist_ok=True)
    # 按补齐长度计算一批的名义 token 槽位数 batch_size × max_seq_len，结果为 int。这个变量后续未使用，实际监督数由 loss_mask 决定。
    tokens_per_iter = args.batch_size * args.max_seq_len
    # 根据设备名是否含 cuda 选择字符串 cuda 或 cpu，供下一步选择精度上下文。
    device_type = "cuda" if "cuda" in args.device else "cpu"

    # 用轮数、批大小和基础 LR 拼出日志运行的默认名称，结果为字符串。SwanLab 可通过环境变量覆盖。
    run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"

    # 构造供 train_epoch 使用的上下文管理器。CPU 使用 nullcontext()，CUDA 使用 autocast() 的默认 FP16 配置。
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast()

    # os.environ.get 读取全局 RANK，缺失时取 -1。转成整数后判断是否为 DDP，得到 bool。
    ddp = int(os.environ.get("RANK", -1)) != -1  # is this a ddp run?
    # 先把本机 rank 和设备名初始化成 0、cuda:0，DDP 初始化时会根据环境变量更新。
    ddp_local_rank, DEVICE = 0, "cuda:0"

    # 设定基准随机种子 1337，用于模型初始化和样本打乱等随机操作。
    base_seed = 1337
    # 设置 PyTorch 随机种子。manual_seed 返回默认 Generator，此处依赖设置种子的副作用。
    # 把RNG状态设成“1337 对应的那个状态”
    # RNG 状态是随机数生成器当前走到哪的完整快照，是一个字节张量。
    torch.manual_seed(base_seed)
    # 显式设置当前 CUDA 设备的种子，返回 None。在无 CUDA 的机器上调用是安全的。
    torch.cuda.manual_seed(base_seed)

    # 有 torchrun 的 RANK 时执行下面的分布式设置。以两张 GPU 为例：
    # 1. 启动两个进程，每张 GPU 放一份相同的模型。
    # 2. 每个进程拿不同的一批样本，各自做前向和反向传播。
    # 3. DDP 在反向传播时同步梯度。执行 AdamW 更新时，各进程使用同步后的梯度，使模型参数保持一致。
    if ddp:
        # 初始化 NCCL 进程组和本机选卡，返回 None，设备写入全局 DEVICE。
        init_distributed_mode()
        # 把设备名字符串转换成 torch.device 对象并放回 args.device。
        args.device = torch.device(DEVICE)
        # 查询当前进程的全局编号，dist.get_rank() 返回 int。
        rank = dist.get_rank()
        # 用基准种子加全局 rank，使各进程拥有不同的随机流。返回 Generator。
        torch.manual_seed(base_seed + rank)
        # 对当前 GPU 显式设置 rank 相关的种子，返回 None。
        torch.cuda.manual_seed(base_seed + rank)

    # 传入参数对象、运行名和主进程布尔值，返回 SwanLab/W&B 运行对象或 None。
    # SwanLab 在线模式的凭据在日志工具内读取，训练脚本从 tracker 接收记录与结束运行的接口。
    tracker = init_training_logger(args, run_name, is_main_process=(not ddp or dist.get_rank() == 0))

    # 传入模型配置，得到随机初始化且已移到指定设备的 model，以及本地 tokenizer。
    model, tokenizer = init_model(lm_config)
    # 传入 JSONL 路径、tokenizer 和最大长度，得到 PretrainDataset。构造时读入样本，取单条时才分词并返回 X/Y/mask。
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # DDP 时构造 DistributedSampler 按 rank 分配样本，默认每轮会打乱并在必要时补齐索引。单进程置 None。
    train_sampler = DistributedSampler(train_ds) if ddp else None
    # 构造可迭代的 DataLoader。每次迭代按下面的参数从 Dataset 取样并组成一批。
    train_loader = DataLoader(
        # train_ds 是上面创建的 Dataset，每条样本提供三张长度相同的一维张量。
        train_ds,
        # 指定本进程的批大小。若末批样本不足且保留末批，实际 B 可小于该值。
        batch_size=args.batch_size,
        # 请求对 CPU 批张量做锁页处理，便于传输到 GPU。在仅用 CPU 的环境中通常跳过。
        pin_memory=True,
        # 保留不足 batch_size 的最后一批。
        drop_last=False,
        # 单进程由 DataLoader 打乱样本。DDP 交给 train_sampler 决定顺序。
        shuffle=(not ddp),
        # 指定加载数据的子进程数，0 表示当前进程负责读取和分词。
        num_workers=args.num_workers,
        # 传入分布式取样器或 None，决定这次 DataLoader 用哪些索引。
        sampler=train_sampler
    )

    # len(train_ds) 返回数据集的样本数，:, 对数字加千位分隔符。Logger 返回 None。
    Logger(f'总数据集大小: {len(train_ds):,} 样本')
    # 只有 DDP 已激活才查询分布式的进程总数。
    if ddp:
        # dist.get_world_size() 返回进程组大小，类型为 int。
        world_size = dist.get_world_size()
        # 用总样本数整除进程数，输出每张 GPU 的近似样本数；实际分配可能有补齐。Logger 返回 None。
        Logger(f'DDP模式: {world_size} GPUs, 每GPU约 {len(train_ds)//world_size:,} 样本')
    # len(train_loader) 返回本进程一次epoch有多少个批次，再打印名义 batch_size：一个批次有多少个样本数，Logger 返回 None。
    Logger(f'每Epoch迭代次数: {len(train_loader):,} (batch_size={args.batch_size})')

    # 根据 dtype 是否为 float16 或 bfloat16 创建 GradScaler。CUDA 不可用时 Scaler 会禁用。
    # GradScaler：PyTorch 混合精度训练的工具。混合精度下，前向用 FP16/BF16 算，但梯度值可能非常小，小到 FP16 表示不了（FP16 最小正规数约 6e-5，更小的会变成 0），这叫梯度下溢。一旦梯度变 0，参数就更新不了。
    # 返回的 scaler 提供 scale、unscale_、step 和 update；CPU 短跑使用禁用模式。
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    # 将模型的参数迭代器和基础学习率交给 AdamW，返回优化器对象。它保存参数引用和训练时的动量统计。
    # 模型参数：内部递归遍历当前模块和子模块，只要参数是通过 nn.Parameter(...) 赋值、或作为 nn.Linear/nn.Embedding/RMSNorm 的属性注册的，就能被找到
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # DDP 下再对模型做包装。单进程直接使用原模型。
    if ddp:
        # 设置 DDP 按名称忽略的集合，这里只列 pos_cis。当前模型的 RoPE 缓冲区名是 freqs_cos 和 freqs_sin。
        model._ddp_params_and_buffers_to_ignore = {"pos_cis"}
        # 传入模型和本机 rank 对应的 GPU 编号，返回 DDP 包装后的模型。后续经此包装器前向和同步梯度。
        model = DistributedDataParallel(model, device_ids=[ddp_local_rank])

    # 将 DataLoader 的批次数存为 iter_per_epoch（int），供调度、时间估算和全局 step 使用。
    iter_per_epoch = len(train_loader)

    # 训练循环从 start_epoch 开始
    for epoch in range(args.epochs):
        # 判断是否存在分布式 sampler。单进程下 DataLoader 已配置 shuffle。
        if train_sampler is not None:
            # 把当前 epoch 传给 sampler，使各进程在同一规则下为新一轮生成新的打乱顺序。返回 None。
            train_sampler.set_epoch(epoch)
        # 把轮号和日志运行对象交给 train_epoch。它遍历本轮各批，执行训练、日志和定期保存，隐式返回 None。
        train_epoch(epoch, tracker)

    # 训练循环结束后，检查是否创建过日志运行。
    if tracker is not None:
        # 无需传参，结束日志运行并处理待写入的日志。在线模式还会收尾同步，调用返回 None。
        tracker.finish()
