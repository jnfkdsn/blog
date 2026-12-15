---
order: 4
title: Flash Attention 原理与实现
updated: 2026-12-14
tags: [attention, softmax, cuda, inference]
status: draft
---

# FlashAttention 原理与实现 {#flash-attention-原理与实现}

把一行注意力分数变成概率，要先知道这一行的归一化分母。但是注意力层通常只交出概率加权后的向量。如果不必把每个概率都交出去，能否一边读分数、一边合并它们对向量的贡献？

[归约专题](../../compile/ai-basics/reduction.md)里，减去局部最大值后，还可以用新的最大值来修正。这一次要修正的有两个量。

## 一张分数矩阵要读写几次 {#attention的缺陷}

考虑单个样本的一个头。暂时没有掩码和 dropout，分数有限。序列长 $N>0$，头维 $d>0$。$Q,K,V$ 都有 $N$ 行、$d$ 列。记

$$
\begin{aligned}
S &= QK^\top / \sqrt d,\\
P &= \mathrm{softmax}_{\mathrm{row}}(S),\\
O &= PV.
\end{aligned}
$$

### 把分数写到显存里 {#问题一-o-n-2-显存占用}

假设按下面三个阶段分别计算，每个阶段把输出交给下一段代码。划分只用来数中间值。实际框架也可能选择合并的实现。

```python
import math
import torch

def attention(Q, K, V):
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    P = torch.softmax(S, dim=-1)
    return P @ V
```

若 $S$ 中每个数占 2 字节，单头的分数占 $2N^2$ 字节。$N=2048$ 时是 8 MiB，$N=8192$ 时是 128 MiB。到了 $N=32768$，一张表已有 2 GiB，32 个头一起保存就需要 64 GiB。若一直保留 `S` 和 `P`，还会再多出同样大小的一张表。

### 从分数到概率 {#问题二-多次显存读写}

先按理想化的读写计数。矩阵乘把缩放并进去，每份矩阵在一次操作中只读一遍或写一遍，跨操作的数据都经过显存。

| 阶段 | 读 | 写 |
| --- | --- | --- |
| 计算分数 | Q、K | S |
| 计算概率 | S | P |
| 计算输出 | P、V | O |

四个 $N\times d$ 的长方形各出现一次，两个 $N\times N$ 的正方形各出现两次。总共传了 $4Nd+4N^2$ 个元素。前面那几行 Python 若把乘法和缩放分开执行，就还得计入相应的中间读写。这里没有测量实际的显存事务。

### 到底需要保留什么 {#问题三-softmax瓶颈}

第一格概率取决于最后一格分数。只拿到前半行就把概率定下来，后半行可能让它出错。不过最终要交出的是

$$
o=\frac{\sum_t e^{s_t-m}v_t}
         {\sum_t e^{s_t-m}}.
$$

这里 $m=\max_t s_t$。假如能修正分子和分母，前半行的每一项就不必各自留在手上。于是问题从保存一整行，变成如何让这两个量在最大值改变后仍然有效。

### 先对齐计算量与传输量 {#roofline分析}

取 $N=2048$、$d=64$。假定上表所有传输都使用两字节元素，合计 34,603,008 字节，即 33 MiB。两次矩阵乘按乘加各计一次，共约 $4N^2d$ 次浮点运算。若另给每个分数粗计 5 次 Softmax 操作，忽略缩放等小项，总计约 $1.095\times10^9$ 次。除以传输字节数约为每字节 31.6 次。

这个数字给出了在上述假设下能靠减少中间读写改变的量。要放进 [Roofline](../cuda/roofline.md)，还得选择与数据类型、矩阵指令及存储层次相符的峰值。用 FP16 的字节数配合普通 FP32 的算力上限，很容易把实现放到错误的一侧。

## FlashAttention 如何逐块求值 {#flash-attention-v1}

### 最大值改变之后 {#online-softmax}

举一行具体的分数。为了手算，把每个值向量暂时缩短成一个数。

```text
s   −5   −2   |  −4   1
v    2    4   |   3   0
```

左半行的最大值是 −2。把两个指数都移到这个基准上，分母 $\ell=e^{-3}+1$，分子 $U=2e^{-3}+4$。它们的比值约为 3.905。

读到右半行，最大值变成了 1。过去算过的每一项都得换一个基准。因为

$$
e^{s-1}=e^{s-(-2)}e^{-3},
$$

旧贡献都要乘上同一个 $e^{-3}$。这个系数可以提到求和外侧，于是只要把两个累积量分别缩小一次，再加上右半行的贡献。

$$
\begin{aligned}
\ell' &= e^{-3}\ell+e^{-5}+1,\\
U' &= e^{-3}U+3e^{-5}+0.
\end{aligned}
$$

现在 $\ell'\approx1.05900$，$U'\approx0.22432$，最终输出约为 0.21182。右端那个最大的分数对应的值恰好是 0。它没有直接增加分子，却让输出从 3.905 降到了约 0.212。如果只留着之前那个 3.905，连过去贡献了多大的权重都不知道。

### 推到任意一块 {#算法推导}

仍固定查询的一行。前面所有块的最大值为 $m$。用它当基准时，指数和为 $\ell$，指数加权的向量和为 $U$，当前输出为 $o=U/\ell$。现在出现一块下标集合 $J$。

$$
\begin{aligned}
m' &=\max(m,\ \max_{t\in J}s_t),\\
\alpha &= e^{m-m'},\\
p_t &= e^{s_t-m'}\quad (t\in J),\\
\ell' &= \alpha\ell+\sum_{t\in J}p_t,\\
U' &= \alpha U+\sum_{t\in J}p_tv_t.
\end{aligned}
$$

因此读完这一块，三个量仍然是**迄今全部分数**在同一个基准上的最大值、分母和分子。初始取 $m=-\infty,\ell=0,U=0$，首个非空块令 $\alpha=0$。逐块重复直到结束，最后除一次就得到了整行的结果。推导按实数算术进行，改变浮点求和次序时低位可以不同。

换成一组查询行，记 $Q_i$ 为第 $i$ 个查询块，$K_j,V_j$ 为第 $j$ 对键值块。上式中的分数来自 $S_{ij}=Q_iK_j^\top/\sqrt d$。最大值和分母各按行保存一个数。把这块的 $p_t$ 排成矩阵 $\widetilde P_{ij}$，所有行需要加上的向量和就可以合成一次矩阵乘 $\widetilde P_{ij}V_j$。处理完它，局部分数就不再需要。

[原论文算法 1](https://arxiv.org/pdf/2205.14135#page=5)保存的是**已经归一化**的 $o$。由于 $U=\ell o$，将上面的更新式代入即可得到论文的形式。

$$
o'=\frac{\alpha\ell\,o+\sum_{t\in J}p_tv_t}{\ell'}.
$$

初始时用零向量作占位，尚未计算比值。这个区别会影响循环里要做几次归一化。

### 内存分析

前面固定了一个查询块来看递推。现在把视野放大到整个程序。哪个块停在片上，直接决定谁要反复搬运。

[原论文算法 1 和定理 2](https://arxiv.org/pdf/2205.14135#page=5)在一个有两层存储的模型里计数。快速存储可容纳 $M$ 个**元素**，$d\le M\le Nd$。要算的是在快速存储与 HBM 之间传递的元素总数。单头、等长、稠密的前向计算使用如下顺序。

```text
依次取一对 K、V 块，放在片上
    对所有 Q 块
        读入 Q 块和这几行旧的 m、ℓ、O
        用当前 K、V 更新它们
        写回新的 m、ℓ、O
```

设一个键块有 $B_c$ 行。$K,V$ 合计只读 $2Nd$ 个元素。外层共 $T_{kv}=\lceil N/B_c\rceil$ 次，每次都要读完 $Q$，还要读写整份输出和每行两个数。每趟的量级为 $\Theta(Nd)$。

在论文的分块取法下，$B_c$ 的量级为 $M/d$。于是 $T_{kv}$ 的量级为 $Nd/M$。两项相乘，得到[附录 B 的结论](https://arxiv.org/pdf/2205.14135#page=23)。

$$
\begin{aligned}
\text{直接保存两张表}&\quad \Theta(Nd+N^2),\\
\text{算法 1}&\quad \Theta(N^2d^2/M).
\end{aligned}
$$

两种算法的矩阵乘仍有 $\Theta(N^2d)$ 的工作量。分块省掉了两张 $N\times N$ 的中间表，还要付出重复读写部分数据的代价。片上空间越大，每次留下的键值块可以越大，扫过 $Q$ 的趟数就有机会越少。这个模型没有把每台 GPU 的缓存、访存合并与实际指令都算进去。

## FlashAttention-2 改了哪些工作 {#flash-attention-v2}

### 延后归一化 {#_1-减少非计算flops}

上面用 $U$ 推导时，已经遇到了 [FlashAttention-2](https://arxiv.org/pdf/2307.08691#page=6) 采用的一项做法。保留未归一化的分子，整行结束再做一次除法。下面只画出更新一行的部分，`delta` 是新块贡献的向量，两边的最大值和分母更新相同。

```text
每块更新归一化输出    o = (alpha * l_old * o + delta) / l_new
每块更新分子          U = alpha * U + delta
                     循环结束后再计算 o = U / l_final
```

两种写法都能把新块与旧贡献放到同一基准上。后一种写法减少了反复对向量做的缩放与归一化，矩阵乘的形状仍然相同。

### 交换循环顺序 {#_2-交换循环顺序}

[FlashAttention-2 第 3.2 节](https://arxiv.org/pdf/2307.08691#page=8)的前向把查询块放到外层。给一个线程块分配几行查询。它把这几行的 $m,\ell,U$ 留在片上，从第一块扫到最后一块 $K,V$，最后写出这几行结果。不同查询块写不同的行，因而可以独立工作。

如果有 3 个查询块、2 对键值块，两种顺序都要处理 6 对组合。原算法的外层先固定第一对键值块，依次更新三份查询状态，再换到第二对。新顺序先固定第一份查询状态，让它用完两对键值块，再处理下一份查询。换来的代价是多组线程块都要取那两对键值块。能不能命中缓存、实际有多少并行任务，需要结合机器再看。原算法若顺序更新同一组状态，也没有并发写冲突。

到了反向，梯度中各项的求和方向不同。记 $dO$ 为上游梯度，$dS$ 为对缩放后分数的梯度。这里 $i,j$ 指单行。

$$
\begin{aligned}
dV_j&=\sum_i P_{ij}\,dO_i,\\
dK_j&=\sum_i dS_{ij}\,Q_i/\sqrt d,\\
dQ_i&=\sum_j dS_{ij}\,K_j/\sqrt d.
\end{aligned}
$$

固定键值块、遍历查询，前两项可以由同一组工作者积完。第三项还要合并不同键值块对同一个 $dQ_i$ 的贡献。论文的反向实现用原子加法处理这项共享更新。文末给出各梯度的推导。

### 一个线程块里的分工 {#_3-warp分工优化}

即使同一个线程块负责的输出行不变，里面几个 warp 的分法仍有影响。[论文图 3 与第 3.3 节](https://arxiv.org/pdf/2307.08691#page=9)比较了两种前向分工。

- 让各个 warp 拿不同的键和值，共同处理几行查询。对于同一行，每个 warp 只算出一部分贡献，最后还要跨 warp 合并。
- 让各个 warp 拿不同的查询行，使用相同的键和值。某一行的贡献都在同一个 warp 里，可以省去上面那次合并。这仍允许取数和共享数据时有其他同步。

两种分工的差别和[沿行切分还是沿列切分](../../compile/ai-basics/sharding.md)很像。要在 Triton 中认出它们，还要查归约轴、数据布局与生成代码，只知道一个块有多少行、多少个 warp 还不能确定每个 warp 拿了哪些行。具体程序见 [Triton Attention](../../compile/triton/cases/attention.md)。

## 附录：反向传播公式推导

已知 $Q,K,V$、前向输出 $O$ 和上游梯度，怎样得到三个输入的梯度？推导时特别留意 Softmax 的那次整行求和。它决定了反向计算能否在不保存整张概率表时继续分块。

以下始终用 $dX=\partial L/\partial X$ 表示标量损失 $L$ 对 $X$ 的梯度。用 $\Delta X$ 表示输入扰动，$\Delta L$ 表示损失的一阶变化。把两个同形状的矩阵对应相乘再求和，记为

$$
\langle A,B\rangle
=\sum_{i,j} A_{ij} B_{ij}
=\mathrm{tr}(A^\top B).
$$

最后一步中，对角线上的每一项是两矩阵对应列的内积。把对角线加起来，就把所有位置都算了一遍。于是要找 $dX$，可以把 $\Delta L$ 中关于 $\Delta X$ 的线性项整理成 $\langle dX,\Delta X\rangle$。

### 1. 输出是概率与值的乘积 {#_1-的反向}

$O=PV$。对 $P$ 和 $V$ 分别加一个小扰动。展开乘积，略去两个扰动的乘积，剩下

$$
\Delta O=(\Delta P)V+P(\Delta V).
$$

把它代入 $\Delta L=\langle dO,\Delta O\rangle$，两项可以分开看。第一项中，把最右边的 $V$ 循环移到迹的开头，便能认出 $\Delta P$ 的系数。

$$
\begin{aligned}
&\langle dO,(\Delta P)V\rangle\\
&=\mathrm{tr}(dO^\top (\Delta P)V)\\
&=\mathrm{tr}(VdO^\top \Delta P)\\
&=\langle dO\,V^\top,\Delta P\rangle.
\end{aligned}
$$

第二项更直接。$dO^\top P=(P^\top dO)^\top$，所以

$$
\langle dO,P(\Delta V)\rangle
=\langle P^\top dO,\Delta V\rangle.
$$

读出两个梯度，再按行展开。

$$
\begin{aligned}
dP &= dO\,V^\top,\\
dP_{ij} &= dO_i\cdot V_j,\\
dV &= P^\top dO,\\
dV_j &= \sum_i P_{ij}\,dO_i.
\end{aligned}
$$

$dP_{ij}$ 是两个长度为 $d$ 的向量的内积。要得到单个 $dV_j$，还得把所有查询行的贡献加起来。

### 2. Softmax 的行内依赖 {#_2-的反向}

固定第 $i$ 行，暂时省掉行号。令 $Z=\sum_t e^{s_t}$，$p_j=e^{s_j}/Z$。改变 $s_k$ 时，只有 $j=k$ 的分子会改变，所有分母都会变。由商法则，

$$
\begin{aligned}
\frac{\partial p_j}{\partial s_k}
&=\frac{\delta_{jk}e^{s_j}}{Z}
-\frac{e^{s_j}e^{s_k}}{Z^2}\\
&=p_j(\delta_{jk}-p_k).
\end{aligned}
$$

当 $j=k$ 时 $\delta_{jk}=1$，否则为 0。用链式法则，把每个概率对 $s_k$ 的贡献加起来。

$$
\begin{aligned}
dS_{ik}
&=\sum_j dP_{ij}\,p_j(\delta_{jk}-p_k)\\
&=p_k dP_{ik}-p_k\sum_j p_j\,dP_{ij}.
\end{aligned}
$$

第二项中，那个和对整行都相同。记它为 $D_i$，把上一步刚算出的 $dP_{ij}$ 代进去。

$$
\begin{aligned}
D_i &=\sum_j P_{ij}\,dP_{ij}\\
    &=\sum_j P_{ij}(dO_i\cdot V_j)\\
    &= dO_i\cdot\left(\sum_j P_{ij}V_j\right)\\
    &= dO_i\cdot O_i .
\end{aligned}
$$

括号里恰好是前向输出。现在只需从 $O$ 与 $dO$ 取两行做内积，就能预先得到一个 $D_i$。把下标换回 $j$，

$$
dS_{ij}=P_{ij}(dP_{ij}-D_i).
$$

这就解释了分块反向的一个关键步骤。如果前向保留了每行的 $m_i,\ell_i$，就可以由一小块分数重算对应的概率 $P_{ij}=e^{S_{ij}-m_i}/\ell_i$。同一块里的 $dP$ 由 $dO$ 和 $V$ 得到，再减去已知的行内积、乘上概率，就得到了该块的 $dS$。不需要为计算 $D_i$ 再单独扫一遍所有键。

还有一种检查办法。给同一行的分数全加一个小常数，概率不变，损失的一阶变化应当为零。把上式沿 $j$ 相加，恰好得到 $D_i-D_i\sum_jP_{ij}=0$。

### 3. 分数来自两组向量的内积 {#_3-的反向}

最后把 $S=QK^\top/\sqrt d$ 的比例因子也带上。为少写几个下标，令 $A=dS/\sqrt d$。分数对损失的一阶贡献为

$$
\begin{aligned}
\langle dS,\Delta S\rangle
&=\langle A,(\Delta Q)K^\top\rangle\\
&\quad+\langle A,Q(\Delta K)^\top\rangle.
\end{aligned}
$$

第一项和输出乘积的推导相同。

$$
\begin{aligned}
&\mathrm{tr}(A^\top(\Delta Q)K^\top)\\
&=\mathrm{tr}(K^\top A^\top\Delta Q)\\
&=\langle AK,\Delta Q\rangle.
\end{aligned}
$$

第二项里要拿到 $\Delta K$ 的系数。利用矩阵与自身转置有相同的迹，再循环移动一项。

$$
\begin{aligned}
&\mathrm{tr}(A^\top Q(\Delta K)^\top)\\
&=\mathrm{tr}((\Delta K)Q^\top A)\\
&=\mathrm{tr}(Q^\top A\,\Delta K)\\
&=\langle A^\top Q,\Delta K\rangle .
\end{aligned}
$$

所以

$$
\begin{aligned}
dQ &= dS\,K/\sqrt d,\\
dK &= dS^\top Q/\sqrt d.
\end{aligned}
$$

同一小块 $dS$ 乘对应的键，贡献给几行 $dQ$。把它转置再乘对应的查询，贡献给几行 $dK$。由此再看[循环次序](#_2-交换循环顺序)，就能解释为什么固定键值块时，$dK$ 和 $dV$ 能在一处积完，$dQ$ 却还要等其他键值块的贡献。
