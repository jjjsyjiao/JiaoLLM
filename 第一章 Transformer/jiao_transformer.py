"""Jiao Transformer · 第一章手写示例。安装 PyTorch 后，运行 python jiao_transformer.py。"""

# 改编自 https://github.com/jingyaogong/minimind 的 model/model_minimind.py。
# 教学版改用原生 PyTorch 与标准库，调整了配置、模型接口和激活函数，并添加中文注释及运行示例。
# 原项目的 Apache 2.0 许可文本见同目录的 MiniMind-LICENSE.txt。

import math
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple, Union, runtime_checkable

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class JiaoConfig:
    """模型配置。每个字段都可以在创建模型时单独调整。"""

    model_type = "jiao"
    dropout: float = 0.0
    bos_token_id: int = 1
    eos_token_id: int = 2
    hidden_act: str = "silu"
    hidden_size: int = 512
    intermediate_size: Optional[int] = None  # 默认根据 hidden_size 计算
    max_position_embeddings: int = 32768
    num_attention_heads: int = 8
    num_hidden_layers: int = 8
    num_key_value_heads: Optional[int] = 2
    vocab_size: int = 6400
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1_000_000.0
    flash_attn: bool = True  # 设为 False 可逐步查看注意力分数的计算

    # 混合专家（MoE）配置，仅在 use_moe=True 时生效
    use_moe: bool = False
    num_experts_per_tok: int = 2  # 每个 token 选择的路由专家数
    n_routed_experts: int = 4  # 路由专家总数
    n_shared_experts: int = 1  # 共享专家数
    scoring_func: str = "softmax"  # 专家评分函数
    aux_loss_alpha: float = 0.1  # 负载均衡辅助损失的权重
    seq_aux: bool = True  # 按序列计算辅助损失
    norm_topk_prob: bool = True  # 将选中专家的权重归一化
    tie_word_embeddings: bool = True  # 输入词嵌入和输出投影是否共用一张表


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        #x / sqrt(mean(x²) + ε) * γ
        # torch.rsqrt：取平方根的倒数
        # 每个 token 单独对 H 个特征求平方均值。keepdim=True 让结果保留为 [T, 1]。
        # self.eps：加 ε
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        #self.weight：乘可学习参数 γ
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6, device=None):
    #freqs：旋转频率；（两维度一组）生成 dim/2 个旋转频率，每个对应一组维度；形状 [dim/2]
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    #t：位置；生成 0, 1, 2, ..., end-1，共 end 个位置；形状 [end]
    t = torch.arange(end, device=freqs.device)
    #freqs：角度； “外积”：位置 m × 频率 θ_i（两两组合相乘），得到角度 m·θ_i；形状 [end, dim/2]
    freqs = torch.outer(t, freqs).float()
    #torch.cat拼两份。freqs_cos/freqs_sin 形状 [end, dim]（前半部分和后半部分数据一致）
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # rotate_half(q)：把q份两份[x1,x2]然后变成[-x2,x1]
    # q_embed = [x1*cos -x2*sin, x2*cos+x1*sin]  给q施加“旋转角度”
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """按头复制，例如两头各重复两份，[kv0, kv1] 变成 [kv0, kv0, kv1, kv1]。"""
    if n_rep == 1:
        return x
    return x.repeat_interleave(n_rep, dim=-2)


# 通常用列表保存每层的 (K, V)。外部动态缓存只需要提供下面两个方法。
KVPair = Tuple[torch.Tensor, torch.Tensor]


@runtime_checkable
class DynamicKVCache(Protocol):
    def get_seq_length(self) -> int: ...
    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> KVPair: ...


KVCache = Union[List[Optional[KVPair]], DynamicKVCache]


def _cache_length(pair: Optional[KVPair]) -> int:
    # 兼容两种空缓存写法：None 和 (None, None)。
    if pair is None:
        return 0
    key, value = pair
    if key is None and value is None:
        return 0
    if key is None or value is None or key.shape != value.shape:
        raise ValueError("同一层的 K 和 V 必须同时存在且形状一致")
    return key.shape[-3]


class Attention(nn.Module):
    def __init__(self, args: JiaoConfig, layer_id: int = 0):
        super().__init__()
        self.layer_id = layer_id
        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        assert args.num_attention_heads % self.num_key_value_heads == 0
        #num_attention_heads：Q的注意力的头数，即“有几头Q”
        self.n_local_heads = args.num_attention_heads
        #num_key_value_heads：KV的注意力的头数，即“有几头KV”
        self.n_local_kv_heads = self.num_key_value_heads
        #n_rep：每个 KV 头需要被复制多少份，才能和 Q 的头数对齐
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        #head_dim：每个头的维度，即“每头有多少维”
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout
        self.flash = args.flash_attn and hasattr(F, 'scaled_dot_product_attention')
        # QK Normalization for training stability (Qwen3-style)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)

    def _update_cache(self, cache: DynamicKVCache, k: torch.Tensor, v: torch.Tensor) -> KVPair:
        # 动态缓存按 [B, 头数, T, 每头维度] 存放数据。单句临时补上批次维。
        single = k.ndim == 3
        if single:
            k, v = k.unsqueeze(0), v.unsqueeze(0)
        k, v = cache.update(k.transpose(1, 2), v.transpose(1, 2), self.layer_id)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        return (k[0], v[0]) if single else (k, v)

    def forward(self,
                x: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # 修改为接收cos和sin
                past_key_value: Optional[Union[KVPair, DynamicKVCache]] = None,
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        # 一句话的 x 形状为 [T, H]，示例中是 [3, 32]。
        seq_len = x.shape[-2]
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 只拆最后一维。Q 由 [3, 32] 变成 [3, 4, 8]，K、V 由 [3, 16] 变成 [3, 2, 8]。
        xq = xq.unflatten(-1, (self.n_local_heads, self.head_dim))
        xk = xk.unflatten(-1, (self.n_local_kv_heads, self.head_dim))
        xv = xv.unflatten(-1, (self.n_local_kv_heads, self.head_dim))

        # Apply QK normalization before RoPE (Qwen3-style)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        # RMSNorm 按每个头的均方根缩放 Q 和 K，不要求均值为 0。

        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])

        # 历史 K、V 沿 token 这一维拼接，末尾三个维度依次是位置、头数、每头维度。
        if isinstance(past_key_value, DynamicKVCache):
            xk, xv = self._update_cache(past_key_value, xk, xv)
        elif past_key_value is not None and past_key_value[0] is not None:
            xk = torch.cat([past_key_value[0], xk], dim=-3)
            xv = torch.cat([past_key_value[1], xv], dim=-3)
        past_kv = (xk, xv) if use_cache else None

        # 把头数移到位置前面，方便每头单独计算。三者的形状都是 [4, 3, 8]。
        xq = xq.transpose(-3, -2)
        xk = repeat_kv(xk, self.n_rep).transpose(-3, -2)
        xv = repeat_kv(xv, self.n_rep).transpose(-3, -2)

        key_len = xk.shape[-2]
        # 有缓存时，当前第一个查询能看到全部历史和它自己。两条计算路径共用这张掩码。
        attn_mask = None
        empty_rows = None
        if not self.flash or key_len != seq_len or attention_mask is not None:
            attn_mask = torch.triu(
                torch.full((seq_len, key_len), float("-inf"), device=xq.device, dtype=xq.dtype),
                diagonal=key_len - seq_len + 1,
            )
            if attention_mask is not None:
                # 只在原有因果掩码上继续遮住填充位置，不能重新放开未来的 token。
                valid = attention_mask.bool().unsqueeze(-2).unsqueeze(-2)
                attn_mask = attn_mask.masked_fill(~valid, float("-inf"))
                # 左侧填充可能让整行都不可见。避免对一整行负无穷做 softmax，最后将其输出清零。
                empty_rows = attn_mask.isneginf().all(dim=-1, keepdim=True)
                attn_mask = attn_mask.masked_fill(empty_rows, 0.0)

        if self.flash:
            dropout_p = self.dropout if self.training else 0.0
            output = F.scaled_dot_product_attention(
                xq, xk, xv, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=attn_mask is None
            )
        else:
            # 每一头的 Q 和 K 的转置相乘，除以根号 d。4 个头各得到一个 [3, 3] 的矩阵。
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + attn_mask
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            # 对 scores 每个元素独立地以概率 p = config.dropout 置 0，其余元素除以 (1-p) 保持期望。评估模式下原样返回。
            # 第 i 个 token 这次前向可能“少看”几个允许看的 token。防止过度依赖某些位置的注意力连接
            scores = self.attn_dropout(scores)
            # 每一头用 [3, 3] 的注意力权重乘 [3, 8] 的 V。
            output = scores @ xv

        if empty_rows is not None:
            output = output.masked_fill(empty_rows, 0.0)

        # 把 4 个头拼回去，[4, 3, 8] → [3, 4, 8] → [3, 32]。
        output = output.transpose(-3, -2).flatten(-2)
        #resid_dropout：防止过度依赖注意力子层的输出
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv


# 根据配置里的名字选择 PyTorch 激活函数。SiLU 也叫 Swish。
ACTIVATIONS = {
    "silu": F.silu,
    "swish": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
    "relu6": F.relu6,
    "leaky_relu": F.leaky_relu,
    "mish": F.mish,
    "hardswish": F.hardswish,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
}


#前馈网络：token 内部的特征加工，是模型表达能力和知识存储的关键部分
class FeedForward(nn.Module):
    def __init__(self, config: JiaoConfig):
        super().__init__()
        #intermediate_size ≈ 8/3 H 再向上取整到 64 的倍数
        if config.intermediate_size is None:
            intermediate_size = int(config.hidden_size * 8 / 3)
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)
        #门控分支
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        #降维
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        #升维
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        # 默认选择 F.silu，直接对门控分支的输出做激活。
        # SiLU(x) = x * sigmoid(x)；sigmoid(x) = 1 / (1 + exp(-x))；exp(-x)=e的-x次方
        # sigmoid(x) 是一个 0 到 1 之间的“软开关”。x越大越趋近于1
        # SiLU(x)：x 很大正数：sigmoid ≈ 1，SiLU ≈ x，几乎线性
        # SiLU(x)：x 很大负数：sigmoid ≈ 0，SiLU ≈ 0
        # 平滑可导
        if config.hidden_act not in ACTIVATIONS:
            raise ValueError(f"未知激活函数 {config.hidden_act!r}，可选值有 {', '.join(ACTIVATIONS)}")
        self.act_fn = ACTIVATIONS[config.hidden_act]

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))  # 门控分支决定各个维度放行多少信息
        features = self.up_proj(x)            # 升维分支提取特征
        return self.dropout(self.down_proj(gate * features))


class MoEGate(nn.Module):
    def __init__(self, config: JiaoConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts

        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux

        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        # nn.Parameter:可训练参数
        #torch.empty(shape) ：分配一块未初始化的内存[self.n_routed_experts, self.gating_dim]，里面的值是垃圾值（不保证 0、不保证随机）。它比 torch.zeros/torch.randn 快，因为不写初始值。
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        #对 self.weight 做 Kaiming 均匀初始化；a 是负斜率参数，sqrt(5) 是 PyTorch nn.Linear 默认的取值
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        seq_len, h = hidden_states.shape[-2:]
        # 路由器对每个 token 单独打分，单句输入已经是 [T, H]。
        hidden_states = hidden_states.reshape(-1, h)
        # x @ W^T，把每个 token 的 H 维向量映射成 4 个专家的分数
        logits = F.linear(hidden_states, self.weight, None)
        if self.scoring_func == 'softmax':
            #dim=-1：沿着张量的最后一维做操
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        #topk_weight：选中专家的权重
        #topk_idx 是每个 token 选中的专家编号
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            #把选中的 top_k 个权重重新归一化，让它们和为 1。这样加权求和时尺度稳定。
            topk_weight = topk_weight / denominator

        #alpha：MoE 负载均衡辅助损失（aux_loss）在总损失里的权重
        #aux_loss：辅助损失；专家使用越不均匀，aux_loss 越大，通过 alpha 加权后加进总损失，推动门控把 token 分散到各个专家。
        if self.training and self.alpha > 0.0:
            bsz = hidden_states.shape[0] // seq_len
            scores_for_aux = scores
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            #负载均衡辅助损失按“序列级”算还是按“batch 级”算
            if self.seq_aux:
                #按序列级算
                #scores_for_aux两维变三维
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                #创建 [B, n_experts] 的零矩阵，准备统计每条序列里每个专家被选中多少次。
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                #scatter_add_（1，index，src）：沿 dim=1 专家维度，把 src 的值累加到 ce 的 index 位置
                #对每条序列 b，统计每个专家被选中的次数
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                    seq_len * aux_topk / self.n_routed_experts) #一条序列总共有 seq_len * aux_topk 次“专家选择”，如果完全均匀，每个专家应该被选 seq_len * aux_topk / self.n_routed_experts 次
                #对专家求和、对 batch 求平均，再乘 alpha
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                #按batch级算
                #one_hot：整个 batch 里每个专家被选中的比例 ce
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)
                #整个 batch 对每个专家的平均门控概率
                Pi = scores_for_aux.mean(0)
                #专家使用频率的缩放
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = 0
        return topk_idx, topk_weight, aux_loss


class MOEFeedForward(nn.Module):
    def __init__(self, config: JiaoConfig):
        super().__init__()
        self.config = config
        #experts 是路由专家（routed experts），由门控网络按 token 动态选择
        self.experts = nn.ModuleList([
            FeedForward(config)
            for _ in range(config.n_routed_experts)
        ])
        self.gate = MoEGate(config)
        if config.n_shared_experts > 0:
            #shared_experts 是共享专家，所有 token 都会经过，不经过路由选择
            self.shared_experts = nn.ModuleList([
                FeedForward(config)
                for _ in range(config.n_shared_experts)
            ])

    def forward(self, x):
        identity = x
        orig_shape = x.shape
        # 使用门控机制选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        # 把所有 token 排成一张表，每行对应一个 token。
        x = x.reshape(-1, x.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        # 训练模式：是“展开（也就是复制num_experts_per_tok份） → 逐专家填 → 合并加权”的流程，中间存了 top_k 份专家输出。
        # 推理模式：是“排序 → 逐专家切片 → 加权 → 直接累加”
        # 训练和推理在 y 的计算上数学等价，都是“选中专家输出的加权和”；训练要梯度、要并行，推理要省显存，所以写法不同。
        # 训练需要梯度：推理模式中的scatter_add_ 和 mul_ 的“原地操作”在训练时可能影响 autograd；
        # PyTorch 的“原地操作”（下划线结尾表示“原地修改，不返回新张量”）；反向传播需要前向时保存的中间值来算梯度；原地操作会改写这些值，导致反向读到错误数据。
        if self.training:
            # 把每个 token 重复 top_k 次。因为每个 token 被分给 top_k 个专家，所以要把这个 token 的输入复制 top_k 份
            # 结果：[B*T*top_k, H]
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)
            #创建输出缓冲区，形状 [B*T*top_k, H]，dtype 是 float16。每个“token-专家”组合的专家输出会写到这里。
            y = torch.empty_like(x, dtype=torch.float16)
            for i, expert in enumerate(self.experts):
                # expert(x[flat_topk_idx == i])：每个expert专家只处理分给它的 token
                # flat_topk_idx == i：逐元素比较，得到一个布尔掩码
                y[flat_topk_idx == i] = expert(x[flat_topk_idx == i]).to(y.dtype)  # 确保类型一致
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity) #共享专家：所有 token 都过，输出直接加到 y 上
        self.aux_loss = aux_loss
        return y

    # 用 argsort 把“token-专家”组合按专家排序，bincount + cumsum 算出每个专家在排序后数组里的区间，然后逐个专家切片取出分给它的 token，批量算 FFN、乘门控权重，再用 scatter_add_ 累加回对应 token 行
    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        expert_cache = torch.zeros_like(x)
        #对 flat_expert_indices 排序，返回索引。argsort 不改变原数组，返回的是“排好序后，每个位置对应原数组的哪个下标”。
        idxs = flat_expert_indices.argsort()
        #flat_expert_indices.bincount()：统计每个专家被选了多少次，得到 [n_0, n_1, n_2, n_3]
        #cumsum：得到每个专家的结束位置
        tokens_per_expert = flat_expert_indices.bincount().cumsum(0).tolist()
        token_idxs = idxs // self.config.num_experts_per_tok
        # 例如 tokens_per_expert = [6, 15, 20, 26]，这 4 个数依次表示各专家在排序后数组中的结束位置。
        # 且token_idxs = [3, 7, 19, 21, 24, 25,  4,  5,  6, 10, 11, 12...] 时
        # 意味token_idxs[:6] -> [3, 7, 19, 21, 24, 25]这6个位置属于专家0处理的token（每个token有可能被多个专家处理，这取决于num_experts_per_tok）
        # 接下来9个位置token_idxs[6:15] -> [4,  5,  6, 10, 11, 12...]属于专家1处理的token...依此类推
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue
            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]]) #mul_：逐元素乘法。直接改 expert_out 自己的内存，不新建张量
            expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out)

        return expert_cache


class JiaoBlock(nn.Module):
    def __init__(self, layer_id: int, config: JiaoConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.self_attn = Attention(config, layer_id)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        #self.input_layernorm(hidden_states)：hidden_states归一化后传入注意力子层
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        #（对注意力子层的结果）残差化
        hidden_states += residual
        # 残差化的结果再进行归一化后，送入mlp子层
        #（对mlp子层的结果）残差化
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


# nn.Module：PyTorch 所有神经网络模块的基类
class JiaoModel(nn.Module):
    def __init__(self, config: JiaoConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        # 每个 token 的编号对应词嵌入表中的一行。
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        #每个元素被置零的概率
        self.dropout = nn.Dropout(config.dropout)
        #layers：当前模块的子模块
        #根据 self.num_hidden_layers 的值，创建对应数量的 JiaoBlock 实例，并把它们放进一个 nn.ModuleList 里
        self.layers = nn.ModuleList([JiaoBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.reset_rope()

    def reset_rope(self):
        # RoPE 表由配置决定，不写入权重文件。构造和加载模型时都在实际权重所在的设备上生成。
        weight = self.embed_tokens.weight
        cos, sin = precompute_freqs_cis(
            dim=self.config.hidden_size // self.config.num_attention_heads,
            end=self.config.max_position_embeddings,
            theta=self.config.rope_theta,
            device=weight.device,
        )
        self.register_buffer("freqs_cos", cos.to(weight.dtype), persistent=False)
        self.register_buffer("freqs_sin", sin.to(weight.dtype), persistent=False)

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[KVCache] = None,
                use_cache: bool = False):
        # 一句话直接传 [T]。多句话一起传时，最后一维仍然是 T。
        if input_ids.ndim not in (1, 2):
            raise ValueError("input_ids 应为一句话的 [T] 或多句话的 [B, T]")
        seq_length = input_ids.shape[-1]
        # 先读历史长度，再更新各层缓存，保证所有层从同一个 RoPE 位置开始。
        dynamic = isinstance(past_key_values, DynamicKVCache)
        if dynamic:
            start_pos = past_key_values.get_seq_length()
        else:
            past_key_values = past_key_values or [None] * len(self.layers)
            if len(past_key_values) != len(self.layers):
                raise ValueError("KV 缓存的层数必须和模型一致")
            lengths = [_cache_length(pair) for pair in past_key_values]
            if len(set(lengths)) > 1:
                raise ValueError("每层 KV 缓存的历史长度必须一致")
            start_pos = lengths[0] if lengths else 0

        end_pos = start_pos + seq_length
        if end_pos > self.config.max_position_embeddings:
            raise ValueError("历史缓存和当前输入的总长度超过了 max_position_embeddings")
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                attention_mask = attention_mask.squeeze(0)
            if attention_mask.shape not in ((end_pos,), (*input_ids.shape[:-1], end_pos)):
                raise ValueError("attention_mask 应覆盖历史缓存和当前输入的全部位置")

        # dropout：防止模型过度依赖某些输入特征维度
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embeddings = (
            self.freqs_cos[start_pos:end_pos],
            self.freqs_sin[start_pos:end_pos]
        )

        presents = past_key_values if dynamic else []
        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values if dynamic else past_key_values[i]
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            if use_cache and not dynamic:
                presents.append(present)

        hidden_states = self.norm(hidden_states)

        #所有 MoE 层的 aux_loss 加起来
        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, MOEFeedForward)
        )

        return hidden_states, presents if use_cache else None, aux_loss


@dataclass
class JiaoOutput:
    """一次前向计算的结果，例如 output.logits 是各个候选 token 的分数。"""

    logits: torch.Tensor                      # [T_keep, V] 每个保留位置的词表分数
    last_hidden_state: torch.Tensor           # [T, H] 最后一层归一化后的向量
    past_key_values: Optional[KVCache]        # 未开启缓存时为 None
    aux_loss: Union[torch.Tensor, int]        # MoE 辅助损失，未启用时为 0

    @property
    def cache(self):
        return self.past_key_values

    def __getitem__(self, name: str):
        # 同时支持 output["logits"] 这种按名字取值的写法。
        return self.cache if name == "cache" else vars(self)[name]


class JiaoForCausalLM(nn.Module):
    """在 Transformer 主体后接一个词表投影层，预测下一个 token。"""

    def __init__(self, config: Optional[JiaoConfig] = None):
        super().__init__()
        self.config = config if config is not None else JiaoConfig()
        self.model = JiaoModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

        # 用均值为 0、标准差为 0.02 的正态分布初始化词嵌入和线性层。
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)

        # 默认共享权重。输入时按编号查表，输出时用同一张表给每个候选 token 打分。
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight

    def load_state_dict(self, state_dict, *args, **kwargs):
        """恢复权重、共享关系和不保存在权重文件中的位置编码。"""
        if self.config.tie_word_embeddings:
            # 有些权重文件只存一份共享参数。补齐另一个名字，其他参数仍按原规则检查。
            embedding, head = "model.embed_tokens.weight", "lm_head.weight"
            if embedding in state_dict and head in state_dict:
                if not torch.equal(state_dict[embedding], state_dict[head]):
                    raise ValueError("输入和输出权重不同，请使用 tie_word_embeddings=False 加载独立权重")
            elif embedding in state_dict or head in state_dict:
                state_dict = state_dict.copy()
                shared = state_dict[embedding] if embedding in state_dict else state_dict[head]
                state_dict[embedding] = state_dict[head] = shared

        result = super().load_state_dict(state_dict, *args, **kwargs)
        if self.config.tie_word_embeddings:
            # assign=True 加载时可能替换参数对象，因此在加载后重新关联。
            self.lm_head.weight = self.model.embed_tokens.weight
        self.model.reset_rope()
        return result

    def forward(
        self,
        input_ids: torch.Tensor,  # 一句话的 token 编号 [T]，也支持批量输入 [B, T]
        attention_mask: Optional[torch.Tensor] = None,  # 标记哪些位置有效
        past_key_values: Optional[KVCache] = None,  # 推理时可传入之前缓存的 K、V
        use_cache: bool = False,  # 是否返回缓存。外部动态缓存会原地更新。
        logits_to_keep: Union[int, torch.Tensor] = 0,
        *,
        cache: Optional[KVCache] = None,  # 也接受新版缓存参数名
    ) -> JiaoOutput:
        if cache is not None:
            if past_key_values is not None and past_key_values is not cache:
                raise ValueError("cache 和 past_key_values 不能指定不同的缓存")
            past_key_values = cache

        # 第一步，得到每个位置的隐藏向量 [T, H]。
        h, past_kvs, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        # 第二步，选择要打分的位置。0 保留全部，1 只保留最后一个，也可以传入位置索引。
        if isinstance(logits_to_keep, int):
            positions = slice(-logits_to_keep, None)
        else:
            positions = logits_to_keep

        # 第三步，投影到词表 [T_keep, V]。训练时通常直接用原始分数计算损失。
        logits = self.lm_head(h[..., positions, :])
        return JiaoOutput(
            logits=logits,
            last_hidden_state=h,
            past_key_values=past_kvs,
            aux_loss=aux_loss,
        )


if __name__ == "__main__":
    # 一个小词表就能演示整个计算过程，无需下载模型或分词器。
    torch.manual_seed(42)  # 固定随机种子，方便重复运行时对照结果
    config = JiaoConfig(
        vocab_size=16, hidden_size=32, max_position_embeddings=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        flash_attn=False,  # 运行手写的注意力计算
    )
    model = JiaoForCausalLM(config).eval()
    input_ids = torch.tensor([3, 4, 5])  # 用示例编号代表「今天」「天气」「预报」
    with torch.no_grad():
        output = model(input_ids)
        # 取最后一个位置（“预报”）的分数，用 softmax 转成下一个 token 的概率。
        next_probs = F.softmax(output.logits[-1], dim=-1)

    print("输入编号的形状 [T]", input_ids.shape)
    print("隐藏向量的形状 [T, H]", output.last_hidden_state.shape)
    print("词表分数的形状 [T, V]", output.logits.shape)
    print("下一个 token 的概率（模型尚未训练，仅演示计算过程）", next_probs)
