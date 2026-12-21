# 第一章 · 用 PyTorch 手写 Transformer

《LLM 三个训练阶段的原理与实战》配套源码 · **Jiao Transformer**

把「今天 / 天气 / 预报」里的「预报」换成「不错」，模型读到「天气」时，对下一个词的预测会跟着变吗？

这一章，我们用一个只有两层的模型，跟着三个词元（token）走一遍从输入编号到输出概率的过程。最后，只改一个编号，就能亲手验证上面的问题。

**整个章节保姆级教学文档请查看：LLM三个训练阶段的原理与实战——Transformer架构.pdf**

## 1. 先跑起来

准备好 **Python 3.9 或更高版本**，有 CPU 就能运行。唯一需要安装的第三方库是 PyTorch，无需下载预训练权重或分词器。

解压后，打开同时放有 [jiao_transformer.py](./jiao_transformer.py) 和 [requirements.txt](./requirements.txt) 的文件夹，在这里打开终端。按你的系统选择一组命令，依次创建虚拟环境、安装依赖、运行示例。

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python jiao_transformer.py
```

**Windows（PowerShell）**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe jiao_transformer.py
```

以后再运行，只需要执行对应的最后一行。如果用 PyCharm，选择刚创建的 `.venv` 作为项目解释器，运行 `jiao_transformer.py`。

## 2. 读懂屏幕上的三个形状

还是拿「今天天气预报」举例。为了方便演示，我们约定「今天」的编号是 `3`，「天气」是 `4`，「预报」是 `5`。把这三个编号按顺序放在一起，就是传给模型的输入。

```python
input_ids = torch.tensor([3, 4, 5])
```

还记得图 1.2 里的 T 么？T 就是输入的 token 个数。这里有 3 个 token，所以 `input_ids` 的形状是 `[3]`。运行后，先看前三行。

```text
输入编号的形状 [T] torch.Size([3])
隐藏向量的形状 [T, H] torch.Size([3, 32])
词表分数的形状 [T, V] torch.Size([3, 16])
```

| 看到的形状 | 这些数字代表什么 |
| --- | --- |
| `[3]` | 依次存放「今天」「天气」「预报」这 3 个 token 的编号。 |
| `[3, 32]` | 一共 3 行，每行用 32 个数（H）表示一个位置的隐藏向量。 |
| `[3, 16]` | 还是 3 行，每行给词表里的 16 个候选 token（V）各打一个分。 |

**为什么只预测下一个 token，却有三组分数？** 因为每读到一个位置，模型都能做一次预测。

| 位置 | 这个位置能看到的内容 | 它在预测什么 |
| --- | --- | --- |
| 0 | 今天 | 「今天」后面接什么 |
| 1 | 今天 / 天气 | 「今天 天气」后面接什么 |
| 2 | 今天 / 天气 / 预报 | 整句话后面接什么 |

所以代码只取最后一个位置的 16 个分数，用 `softmax` 转成 16 个概率。

```python
next_probs = F.softmax(output.logits[-1], dim=-1)
```

`output.logits[-1]` 取的是最后一行，`dim=-1` 表示让这一行的 16 个分数一起做 softmax，得到的 16 个概率加起来约等于 1。

那想知道「今天天气」后面是「预报」的概率呢？取第二行 `output.logits[1]` 做 softmax，再取编号为 5 的那个值。这里的 `1` 是「天气」在输入里的位置，`5` 是「预报」在词表里的编号。

> 模型的权重是随机初始化的，还没经过训练。能看到上面的形状和最后一组概率，就说明你跑通了一次前向计算。至于模型怎样学会合理地接话，我们在预训练一章继续讲。

## 3. 对照讲义读源码

建议从文件末尾的 `if __name__ == "__main__":` 开始。找到 `output = model(input_ids)`，调用模型时，PyTorch 会执行它的 `forward` 方法。下面按数据流动的顺序列出了阅读路线。比如，想看 `JiaoModel.forward`，先搜索 `class JiaoModel`，再往下找到 `def forward`。

| 想弄明白的问题 | 从哪里看 | 重点看什么 |
| --- | --- | --- |
| 输入编号怎么变成向量？ | `JiaoModel.forward` | `self.embed_tokens(input_ids)` 按编号取出词嵌入表中对应的行。 |
| 一层 Transformer 做了什么？ | `JiaoBlock.forward` | 先看注意力，再看前馈网络。两次残差连接都把原来的输入加了回来。 |
| 模型怎么利用词序和上下文？ | `Attention.forward` | 找到 Q、K、V，跟进 `apply_rotary_pos_emb` 看位置怎样影响 Q 和 K，再看注意力分数和因果掩码。 |
| 每个位置的特征怎样更新？ | `FeedForward.forward` | 看 `gate * features`，再看 `down_proj` 怎样把维度变回 32。 |
| 最后怎样给候选词打分？ | `JiaoForCausalLM.forward` | `self.lm_head` 把每个位置的 32 个数变成 16 个词表分数。 |

演示入口专门设置了 `flash_attn=False`，所以你能在 `Attention.forward` 里逐行看到打分、遮住未来位置、计算权重的过程。第一次阅读可以跳过混合专家（MoE）和历史键值缓存（KV Cache），示例都没有开启。

## 4. 改掉「预报」，前面的预测会变吗？

在 `jiao_transformer.py` 末尾另起一行，粘贴下面的代码。保留开头的四个空格，让 `with` 和文件末尾的 `print` 对齐。保存后重新运行。

```python
    with torch.no_grad():
        # 保持同一个模型，只把第三个编号从 5（预报）换成 6（不错）。
        changed = model(torch.tensor([3, 4, 6]))
        for i in range(3):
            same = torch.allclose(output.logits[i], changed.logits[i])
            print(f"位置 {i} 的分数相同吗？{same}")
```

你会看到前两个位置相同，第三个位置发生了变化。

```text
位置 0 的分数相同吗？True
位置 1 的分数相同吗？True
位置 2 的分数相同吗？False
```

关键在位置 1。模型要根据「今天 / 天气」预测接下来是什么。如果它能提前看到「预报」，就等于做题时看到了答案。**因果掩码**把右边的位置遮住了，所以你换掉第三个 token，前两个位置的分数仍然相同。

再试一次，把实验里的输入改成 `[3, 6, 5]`。这次只改中间的编号。运行之前，先猜猜哪个位置的分数一定不会变。

## 常见问题

- **能一次传多句话么？**　可以。单句直接传 `[T]`。批量输入仍然支持 `[B, T]`，B 表示一次传几句话，对应的隐藏向量和词表分数形状分别是 `[B, T, H]` 和 `[B, T, V]`。
- **提示 `No module named 'torch'`**　确认安装和运行使用的是同一个 Python。上面的命令都指定了 `.venv` 中的解释器。
- **出现 `Failed to initialize NumPy` 警告**　部分版本的 PyTorch 启动时会尝试加载 NumPy。本章没有用到它，如果后面正常输出了形状和概率，可以忽略这条警告。
- **提示 `index out of range`**　演示词表只有 16 项，编号范围是 `0` 到 `15`。讲义中真实分词器产生的大编号不能直接放进这张小表。
- **为什么自己创建模型时维度不同？**　`JiaoConfig()` 默认使用 8 层和 512 维。文件末尾的演示把它们缩小到了 2 层和 32 维，便于在普通电脑上观察每一步。
