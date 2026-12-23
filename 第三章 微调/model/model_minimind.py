# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Config
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

from transformers import PretrainedConfig


class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"

    def __init__(
            self,
            dropout: float = 0.0,
            bos_token_id: int = 1,
            eos_token_id: int = 2,
            hidden_act: str = 'silu',
            hidden_size: int = 512,
            intermediate_size: int = None,
            max_position_embeddings: int = 32768,
            num_attention_heads: int = 8,
            num_hidden_layers: int = 8,
            num_key_value_heads: int = 2,
            vocab_size: int = 6400,
            rms_norm_eps: float = 1e-05,
            rope_theta: int = 1000000.0,
            flash_attn: bool = True,
            ####################################################
            # Here are the specific configurations of MOE
            # When use_moe is false, the following is invalid
            ####################################################
            use_moe: bool = False,
            num_experts_per_tok: int = 2,
            n_routed_experts: int = 4,
            n_shared_experts: int = 1,
            scoring_func: str = 'softmax',
            aux_loss_alpha: float = 0.1,
            seq_aux: bool = True,
            norm_topk_prob: bool = True,
            tie_word_embeddings: bool = True,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        # safetensors 只保存一份共享权重，HF 重载时据此恢复输出层。
        self.tie_word_embeddings = tie_word_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.flash_attn = flash_attn
        ####################################################
        # Here are the specific configurations of MOE
        # When use_moe is false, the following is invalid
        ####################################################
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = n_routed_experts  # 总的专家数量
        self.n_shared_experts = n_shared_experts  # 共享专家
        self.scoring_func = scoring_func  # 评分函数，默认为'softmax'
        self.aux_loss_alpha = aux_loss_alpha  # 辅助损失的alpha参数
        self.seq_aux = seq_aux  # 是否在序列级别上计算辅助损失
        self.norm_topk_prob = norm_topk_prob  # 是否标准化top-k概率


# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Model
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

import math
import torch
from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        #x / sqrt(mean(x²) + ε) * γ
        # torch.rsqrt：取平方根的倒数
        # mean(-1) ：表示沿着 H 这一维求平均，对每个 (b,t) 位置分别算自己隐藏向量的平方均值；keepdim=True 让结果保持 [B,T,1]，方便广播回去逐元素相除。 RMSNorm 是“每个 token 内部、跨隐藏维度”的归一化，不跨 token、不跨样本。
        # self.eps：加 ε
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        #self.weight：乘可学习参数 γ
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6):
    #freqs：旋转频率；（两维度一组）生成 dim/2 个旋转频率，每个对应一组维度；形状 [dim/2]
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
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

#复制前:  [kv0, kv1] 复制后:  [kv0, kv0, kv0, kv0, kv1, kv1, kv1, kv1]
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]   # [B, T, H_kv, 1, D]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim) # [B, T, H_kv, n_rep, D]
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim) # [B, T, H_kv*n_rep, D]
    )


class Attention(nn.Module):
    def __init__(self, args: MiniMindConfig, layer_id: int = 0):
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
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attn
        # QK Normalization for training stability (Qwen3-style)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)
        # print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")

    def forward(self,
                x: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # 修改为接收cos和sin
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        # x:[B,T,H]
        bsz, seq_len, _ = x.shape
        # xq, xk, xv ：[B,T,H_Q/kv]
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # xq, xk, xv ：三维变四维  ：[B,T,N_Q/kv,H_D] N_Q/kv有多少头，H_D每头有多少维
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # Apply QK normalization before RoPE (Qwen3-style)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        #对最后一维进行归一化，H_D 均值 0、方差 1（归一化后的典型假设），对下面注意力分数矩阵有用

        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])

        # kv_cache实现
        if isinstance(past_key_value, Cache):
            # HF 的缓存形状是 [B, heads, T, dim]，MiniMind 内部是 [B, T, heads, dim]。
            keys, values = past_key_value.update(xk.transpose(1, 2), xv.transpose(1, 2), self.layer_id)
            xk, xv = keys.transpose(1, 2), values.transpose(1, 2)
        elif past_key_value is not None and past_key_value[0] is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        # transpose：第 1 维和第 2 维互换，其他维度不变（注意：维度是从0开始的）
        xq, xk, xv = (
            xq.transpose(1, 2), # [B, T, N_q, H_D] → [B, N_q, T, H_D]
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2)
        )

        if self.flash and seq_len != 1:
            dropout_p = self.dropout if self.training else 0.0
            attn_mask = None
            # 有 padding 或缓存前缀时，显式合并掩码，避免同时传 attn_mask 和 is_causal=True。
            key_len = xk.size(-2)
            if attention_mask is not None or key_len != seq_len:
                attn_mask = torch.ones(seq_len, key_len, dtype=torch.bool, device=x.device).tril(key_len - seq_len)
                if attention_mask is not None:
                    attn_mask = attn_mask & attention_mask[:, None, None, :].bool()
            output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask,
                                                    dropout_p=dropout_p, is_causal=attn_mask is None)
        else:
            # xk transpose(-2, -1)：交换倒数第二维和倒数第一维 。输出:  [B, N_q, H_D, T]
            # @ 矩阵相乘：xq[B, N_q, T，H_D] 和上面相乘 = [B, N_q, T, T] 这就是注意力分数矩阵
            # / math.sqrt(self.head_dim)目的：点积 Q·K 的方差随 head_dim 线性增长，除以 sqrt(head_dim) 把方差拉回约 1，防止 softmax 饱和、梯度消失，让注意力权重分布更健康
            # 除以标准差后方差变成 1
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            #加因果掩码，让每个 token 只能看到自己和左边的 token，看不到右边的（未来的）token
            # triu = upper triangular（上三角）。它保留矩阵的上三角部分，其余置 0。
            # 逐元素相加：允许位置：scores + 0 = scores，不变 ；禁止位置：scores + (-inf) = -inf
            scores = scores + torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device), #创建一个 [T, T] 的张量，所有元素都是 -inf：
                diagonal=1 #diagonal=1 表示从主对角线往上偏移 1 的位置开始保留
            ).unsqueeze(0).unsqueeze(0)  # unsqueeze(0)在第0维插入一个长度为 1 的新维度；：[T, T] → [1, T, T] → [1, 1, T, T]

            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            # 对 scores 每个元素独立地以概率 p = config.dropout 置 0，其余元素除以 (1-p) 保持期望。评估模式下原样返回。
            # 第 i 个 token 这次前向可能“少看”几个允许看的 token。防止过度依赖某些位置的注意力连接
            scores = self.attn_dropout(scores)
            #  [B, N_q, T, H_D] = [B, N_q, T, T] * [B, N_q, T, H_D]
            output = scores @ xv

        #output.transpose(1, 2)：[B, T, N_q, H_D]
        #reshape(bsz, seq_len, -1)四维变回三维
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        #resid_dropout：防止过度依赖注意力子层的输出
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

#前馈网络：token 内部的特征加工，是模型表达能力和知识存储的关键部分
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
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
        #ACT2FN：Hugging Face 的激活函数映射表； hidden_act: str = 'silu'；
        # SiLU(x) = x * sigmoid(x)；sigmoid(x) = 1 / (1 + exp(-x))；exp(-x)=e的-x次方
        # sigmoid(x) 是一个 0 到 1 之间的“软开关”。x越大越趋近于1
        # SiLU(x)：x 很大正数：sigmoid ≈ 1，SiLU ≈ x，几乎线性
        # SiLU(x)：x 很大负数：sigmoid ≈ 0，SiLU ≈ 0
        # 平滑可导
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        #self.act_fn(self.gate_proj(x))：SiLU(gate) → 激活后的门；gate 分支让 FFN 能“按输入内容选择放行哪些维度”
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(self, config: MiniMindConfig):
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
        import torch.nn.init as init
        #对 self.weight 做 Kaiming 均匀初始化；a 是负斜率参数，sqrt(5) 是 PyTorch nn.Linear 默认的取值
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        #三维变两维
        hidden_states = hidden_states.view(-1, h)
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
    def __init__(self, config: MiniMindConfig):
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
        bsz, seq_len, _ = x.shape
        # 使用门控机制选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        #三维变两维度[B*T, H]
        x = x.view(-1, x.shape[-1])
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
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        token_idxs = idxs // self.config.num_experts_per_tok
        # 当tokens_per_expert = [6, 15, 20, 26]，tokens_per_expert.shape[0]即为专家数量（此时为4）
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


class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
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
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        #第一次训练时Embedding整张表由 RNG 按 base_seed 做标准正态随机初始化
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        #每个元素被置零的概率
        self.dropout = nn.Dropout(config.dropout)
        #layers：当前模块的子模块
        #根据 self.num_hidden_layers 的值，创建对应数量的 MiniMindBlock 实例，并把它们放进一个 nn.ModuleList 里
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # freqs_cos：每个位置每个维度的 cos 值
        # freqs_sin：每个位置每个维度的 sin 值
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.hidden_size // config.num_attention_heads,
                                                    end=config.max_position_embeddings, theta=config.rope_theta)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[Union[Cache, List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
                use_cache: bool = False,
                **kwargs):
        batch_size, seq_length = input_ids.shape
        hf_cache = isinstance(past_key_values, Cache)
        if hf_cache:
            start_pos = past_key_values.get_seq_length()
        else:
            past_key_values = past_key_values or [None] * len(self.layers)
            first_key = past_key_values[0][0] if past_key_values[0] is not None else None
            start_pos = first_key.shape[1] if first_key is not None else 0

        # dropout：防止模型过度依赖某些输入特征维度
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length]
        )

        presents = []
        for layer_idx, layer in enumerate(self.layers):
            past_key_value = past_key_values if hf_cache else past_key_values[layer_idx]
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            if not hf_cache:
                presents.append(present)

        hidden_states = self.norm(hidden_states)

        #所有 MoE 层的 aux_loss 加起来
        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, MOEFeedForward)
        )

        return hidden_states, past_key_values if hf_cache else presents, aux_loss

#PreTrainedModel 让模型“能存能取、有配置”，GenerationMixin 让模型“能生成文本”
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    # 声明 lm_head.weight 是 embed_tokens.weight 的合法别名
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        #由 RNG 按 base_seed 做 Kaiming 均匀初始化
        # Kaiming两种模式：
        # fan_in 模式（默认）：方差与输入维度成反比，适合前向传播稳定
        # fan_out 模式：方差与输出维度成反比，适合反向传播稳定
        # bias=False 表示这一层只学权重矩阵 W，不学偏置 b，计算是 y = xW^T 而不是 y = xW^T + b。Transformer 里常见这种写法，因为后续的 Norm 会吸收偏置作用，省掉能减少参数、简化计算，也是 LLaMA 系架构的惯例
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        #把embed_tokens权重指向lm_head，两人共享一份内存
        #注意：此处相当于用lm_head的向量值覆盖了embed_tokens的向量值。
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()  #如果 __init__ 方法里没有调用 self.post_init()，all_tied_weights_keys这个属性就不会被创建

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiniMindModel):
            # from_pretrained 在 meta 设备构造模型后会重新分配非持久缓冲区。
            # RoPE 表不在权重文件里，必须在加载时按训练配置恢复。
            cos, sin = precompute_freqs_cis(self.config.hidden_size // self.config.num_attention_heads,
                                            self.config.max_position_embeddings, self.config.rope_theta)
            module.freqs_cos.copy_(cos)
            module.freqs_sin.copy_(sin)

    #整个模型的前向入口，它把输入 token 一路算到输出 logits。
    # input_ids：[n, hidden_size] 的 token ID，训练时就是你的 X
    # attention_mask：标记哪些位置有效，预训练里通常不传，靠因果掩码
    # past_key_values：推理时缓存的历史 K/V，训练时为 None
    # use_cache：是否返回新的 KV 缓存，训练时 False
    # logits_to_keep：只保留最后几个位置的 logits，推理生成时常用；默认 0 表示全保留
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[Union[Cache, List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **args):
        # 新版 Transformers 的 generate 用 cache 传参，旧版和原生调用用 past_key_values。
        if past_key_values is None:
            past_key_values = args.pop("cache", None)
        h, past_kvs, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # h[B, T, H]
        # h[:, slice_indices, :] 在序列维 T 上按 slice_indices 切片，得到 [B, T_keep, H]
        # lm_head：把 [B, T_keep, H] 映射成 [B, T_keep, V]
        logits = self.lm_head(h[:, slice_indices, :])
        output = CausalLMOutputWithPast(logits=logits)
        output["last_hidden_state"] = h
        output["aux_loss"] = aux_loss
        if use_cache:
            cache_key = "cache" if hasattr(output, "cache") else "past_key_values"
            output[cache_key] = past_kvs
        return output
