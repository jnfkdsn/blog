---
order: 10
title: 大模型中的 Transformer 层与 FFN
---

# 大模型中的 Transformer 层与 FFN

一个语言模型接收 token 序列，为下一个 token 计算分数。模型内部不断变化的是每个位置的向量表示：Attention 把其他位置的信息汇入当前位置，FFN 再用一组学到的非线性变换处理这个向量。许多层重复这两种工作，最后将向量投影到词表，得到预测分数。

MoE 改造的主要对象就是其中的 FFN。理解它之前，需要先看清 FFN 接收的是什么、它与 Attention 如何协作，以及为什么它天然可以按 token 分组执行。这里从完整模型走到单个 FFN，再把计算整理成后续专家算子需要的矩阵形式。

## 1. 从 token 到预测分数

### 1.1 token、位置与隐藏向量

分词器把文本变成整数序列。整数表示词表中的条目，例如一段文本得到 `[12, 83, 6]`。Embedding 根据这些编号取出向量，每个向量有 D 个分量。若同时处理 B 条、每条 S 个 token 的序列：

| 对象 | 形状 | 含义 |
|---|---|---|
| `token_ids` | `[B,S]` | 词表编号 |
| `embedding.weight` | `[V,D]` | V 个词表条目的向量 |
| `hidden` | `[B,S,D]` | 每个位置当前的表示 |
| `logits` | `[B,S,V]` | 每个位置对后继 token 的预测分数 |

Embedding 的这一步可以写成 `hidden[b,s,:] = weight[token_ids[b,s],:]`。它已经是一种按索引取行的 gather。后面的矩阵乘处理的是这些向量，词表编号本身不参与点积。

位置也需要进入模型。同一个词出现在不同位置时，Attention 需要知道它们的相对或绝对位置。可学习位置向量、RoPE 等方案提供这类信息。本节的小模型使用可学习的绝对位置向量，便于把完整调用过程写出来；后续 MoE 处理的是已经含上下文和位置信息的隐藏向量。

### 1.2 Decoder 层的两条残差支路

采用常见的 Pre-Norm 组织方式，一层可以写成：

$$
U=X+\operatorname{Attention}(\operatorname{Norm}_1(X)),\qquad
Y=U+\operatorname{FFN}(\operatorname{Norm}_2(U)).
$$

两条支路都输出 `[B,S,D]`，因此可以和进入支路之前的向量相加。残差保留原来的信息通路；Attention 和 FFN 学习怎样增添或修正表示。Norm 控制进入子层的数值尺度。以 RMSNorm 为例，对每个 token 的 D 个分量计算：

$$
\operatorname{RMSNorm}(x)_d=
g_d\frac{x_d}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1}x_j^2+\epsilon}}.
$$

g 是可学习的缩放参数。统计量沿隐藏维计算，不会把不同 token 混在一起。

![完整模型与一个 Decoder 层的展开](../images/moe_decoder.svg)

图中的主线传递同一组 token 的隐藏状态。Attention 支路读取多个位置；FFN 支路分别变换每个位置。后面把 FFN 替换成 MoE 时，这条残差连接以及输入输出形状仍然可以保留。

## 2. Attention 怎样引入上下文

### 2.1 从隐藏状态得到 Q、K、V

对归一化后的输入做三个投影，再分成 H 个 head。每个 head 的宽度记为 d，满足 `D=H*d`：

```text
X                         [B,S,D]
Q=XWq, K=XWk, V=XWv       [B,S,D]
拆 head 并交换维度          [B,H,S,d]
Q @ K.transpose(-1,-2)    [B,H,S,S]
softmax(scores) @ V       [B,H,S,d]
合并 head，再乘 Wo         [B,S,D]
```

单个 head 中，位置 i 的 query 与各位置的 key 做点积，得到相似性分数；Softmax 将分数变成权重，再对 value 加权求和。于是输出位置 i 可以携带其他 token 的信息。缩放项 `1/sqrt(d)` 用于控制点积分数的尺度。[Transformer 原始论文](https://arxiv.org/abs/1706.03762)

自回归语言模型训练时，要用位置 i 以前的信息预测下一个 token，因此给分数加上因果约束 `j <= i`。不允许的位置先填为负无穷，Softmax 后权重为零。这条约束决定了哪些值有资格影响输出，也是后面 KV cache 能成立的基础。

### 2.2 一段完整的 Attention 计算

下面摘自[可运行小模型](../../../../../examples/shared/models/mini_decoder.py)。q、k、v 已经拆成 head；有缓存时，k、v 还包括之前的位置。代码的局部变量 `d` 表示完整隐藏宽度 D，因此每个 head 的宽度写成 `d // self.heads`。

```python
query_pos = past_len + torch.arange(s, device=x.device)
key_pos = torch.arange(k.shape[2], device=x.device)
allowed = key_pos[None, :] <= query_pos[:, None]
scores = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
p = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
a = (p @ v).transpose(1, 2).reshape(b, s, d)
x = x + self.proj(a)
```

`allowed` 的两维分别是 query 和 key，缓存长度通过 `past_len` 改变 query 的绝对位置。例如已有四个 token、这次输入一个 token，则当前 query 位置为 4，可以读取 key 0 到 4。若简单使用一个从零开始的 `1×5` 下三角掩码，它只会读到 key 0，语义就变了。

真实系统还会选择分组查询、多查询、不同位置编码和高效 Attention kernel。这里建立的是公共的数据关系；在线 Softmax 如何避免完整保存 `[S,S]` 分数矩阵，见[Attention 算法章](../cases/attention.md)。

## 3. FFN 为什么可以按 token 独立计算

Attention 已经完成位置之间的信息交换。FFN 在每个位置上使用相同权重，对 D 维向量作非线性变换。传统两层 FFN 的形式是：

$$
\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2.
$$

中间宽度 F 往往大于 D。第一层把向量送入较宽的特征空间，非线性激活改变各特征的响应，第二层投影回 D。中间的非线性很关键：若去掉它，两次线性变换可以合成一次线性变换，表达能力会改变。

两个 token 的输出分别取决于各自的输入向量。把 `[B,S,D]` 合并成 `[T,D]`，其中 `T=B*S`，整个 FFN 就成为矩阵乘。这里合并的是批次和序列两维；计算仍然保留每一行的身份。

## 4. SwiGLU 的三次投影

### 4.1 门控分支与数值分支

后续采用无 bias 的 SwiGLU 专家，数学约定中的权重方向如下：

$$
G=XW_g,\quad U=XW_u,\quad
Z=\operatorname{SiLU}(G)\odot U,\quad Y=ZW_d.
$$

`SiLU(g)=g*sigmoid(g)`，`⊙` 表示逐元素乘法。两次输入投影都得到 `[T,F]`，激活后的 G 调制 U，再由最后一次投影回到 `[T,D]`。[GLU/SwiGLU 论文](https://arxiv.org/abs/2002.05202)

| 权重或中间值 | 形状 | 在下一步的作用 |
|---|---|---|
| `Wg, Wu` | 各 `[D,F]` | 从隐藏向量生成两条分支 |
| `G, U, Z` | 各 `[T,F]` | 同一 token 的中间特征 |
| `Wd` | `[F,D]` | 恢复模型隐藏宽度 |
| `Y` | `[T,D]` | 与残差或专家合并相接 |

可执行的参考函数就是：

```python
def swiglu(x, gate, up, down):
    return (F.silu(x @ gate) * (x @ up)) @ down
```

代码里的 `gate` 是 FFN 的门控投影矩阵。下一章的 router 会在多个专家之间作选择；它是另一组参数、另一个计算对象。先把两者的作用分开：这里的门控调节一个专家内部的特征，router 决定调用哪些专家。

PyTorch `nn.Linear(D,F)` 保存的 weight 是 `[F,D]`，forward 使用它的转置。本文数学公式和实验独立函数统一使用 `[D,F]`，因此可以直接写 `x @ gate`。

### 4.2 参数、计算和中间存储

忽略 bias，三个权重矩阵共有 `3*D*F` 个参数。按一次乘加计两次浮点操作，T 个 token 的三次矩阵乘约为：

$$
\text{FLOPs}=6TDF.
$$

此外还有 SiLU 和逐元素乘法。G、U、Z 若分别保存，需要多次读写 `[T,F]` 张量；实现可以合并两次输入投影，或在合适位置融合激活，改变这部分存储成本。

T 大时，每份权重可以服务许多行输入，矩阵乘更容易形成较大的 tile。T 很小时，计算量随 T 下降，但一次调用仍需读取相关权重并提交 kernel。后续 MoE 会进一步把 T 行分给多个专家，使每个专家得到的行数 `T_e` 成为重要的性能变量。

可以先单独计算权重的复用收益。FP16 SwiGLU 的三份矩阵共占 `6DF` 字节，处理 T 行的主要计算量为 `6TDF` FLOPs。假设每份权重从所考察的存储层读一次，则以权重流量为分母的算术强度为：

$$
I_{weights}=\frac{6TDF}{6DF}=T\quad\text{FLOPs/byte}.
$$

这说明批量增大为何有利于摊薄读权重的成本。实际算术强度还要计入输入、输出、中间结果和重复加载；缓存驻留决定哪些字节会到达 DRAM。MoE 应把 T 换成每个专家实际收到的行数 $M_e$。均衡分组时平均为 $Tk/E$，偏斜分组则需要逐组计算。因而 Prefill/Decode 的性能判断要继续看实际批量、活跃专家和硬件带宽。

## 5. Prefill、Decode 与 KV cache

Prefill 接收一段已有文本，一次处理它的多个 token。Decode 为每条活跃序列计算新 token，通常每条序列新增一行隐藏状态。设 batch 为 B，新 token 数为 S_new，则 FFN 处理 `T=B*S_new` 行。

Attention 还要读取历史。因果 Attention 保证旧位置的输出不依赖未来 token，因此在固定模型、相同位置处理和推理设置下，旧位置的 K、V 可以缓存。第 l 层有自己的 K、V，下一次调用只追加该层新位置产生的值。

```text
Prefill 5 个 token：
  Q 有 5 行，K/V 有 5 行 → 得到 5 行输出，缓存 5 行 K/V

下一轮 Decode：
  Q 有 1 行，追加 1 行 K/V → 当前 Q 读取 6 行 K/V
  FFN 只处理当前这 1 行隐藏向量
```

这解释了两种不同的扩展方式：历史越长，Attention 需要访问的 K/V 越多；专家 FFN 的直接工作量主要随本轮输入的 token 数变化。实际服务可以把多个请求的新 token 合在同一批里，再进行专家路由。

模型最后将隐藏向量投影为词表分数。生成时从最后位置的分数选择下一 token，再送入下一轮；训练时通常同时对多个位置计算后继 token 的损失。缓存的是中间 K/V，模型仍要为新 token 执行投影、Attention 和 FFN。

## 6. 用小模型检查这些关系

配套实现包含两层 Decoder、可学习位置向量、RMSNorm、因果多头 Attention、SwiGLU 和词表投影。随机权重用于核对计算关系。

实际 CPU FP64 对照的输入是 `[2,5]` 个 token，D=16、H=4、F=24：

| 观察 | 实际结果 |
|---|---|
| 完整模型输出 | `[2,5,32]` |
| 每层 K 或 V 的缓存 | `[2,4,5,4]` |
| 一次处理五个 token，与逐个输入并复用 cache | 最大绝对误差 `4.44e-16` |
| 只改变最后一个 token，前四个位置的 logits | 最大差异 `0` |
| 批量执行 SwiGLU，与逐行执行 | 数值核对通过 |
| 单层 FFN 参数 / 三次矩阵乘 FLOPs | `1152` / `23040` |

结果保存在[模型关系核验](../../../../../examples/triton/results/irregular/model.json)。从 blog 根目录、使用已安装 PyTorch 的 Python 运行：

```bash
python examples/triton/irregular/model.py
```

输出默认写入 `examples/triton/runs/irregular/model.json`。需要观察缓存时，可以在 `MiniDecoder.forward` 返回处查看每层 `(k,v)` 的形状。

## 7. 理解与推演

想看门控分支怎样逐位置改变残差流，可以对读[前馈网络与 SwiGLU](../../../../book/courses/language-models/transformer/ffn.md)。本组接下来聚焦 FFN 如何变成条件计算的专家层。

1. 有三条序列，每条已有 100 个 token，本轮各新增一个。单层 FFN 的 T 是多少？这一层 Attention 每个 query 可读取多少个 key？
2. 将一批 token 的行顺序打乱，分别执行同一个 SwiGLU 后再恢复行顺序，结果怎样变化？如果在 Attention 前同样打乱行，却保持位置和 mask 不变，会发生什么？
3. D 不变、F 翻倍时，FFN 参数量、矩阵乘计算量和中间张量元素数分别怎样变化？

接下来进入[MoE 的路由与条件计算](./02_moe_semantics.md)：保留 `[T,D] → [T,D]` 的接口，为不同 token 选择不同的 FFN 权重。
