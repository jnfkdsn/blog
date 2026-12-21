---
updated: 2026-12-21
description: 从块内各次写入的预测误差出发，导出带遗忘门的单位下三角系统，对照实际代码中的两组预计算和出口。
keywords: Gated DeltaNet、分块训练、下三角求解、Delta Rule、WY 表示、块内依赖
pageClass: compact-tables
---

<script setup>
import BlockPlan from './BlockPlan.vue'
</script>

# Gated DeltaNet 的分块计算与下三角求解

Mamba-2 的每次写入 $b_tx_t^\top$ 可以从这一层的输入直接算出。Gated DeltaNet 要写的是 $k_te_t^\top$，其中 $e_t$ 还取决于旧状态给出的预测。把这两种模型用同一个分块公式硬套，最容易漏掉前几次写入对后面预测的影响。

解决办法是把一块里**实际要写入的残差**当成未知数。它们之间的依赖有明确的先后顺序，正好构成一组下三角方程。

## 从入口状态展开每一步的预测

一块有 $m$ 步，入口为 $S_0$。按第 27 章的约定，先衰减再校正，

$$
\begin{aligned}
e_i&=\beta_i(v_i-\alpha_i S_{i-1}^\top k_i),\\
S_i&=\alpha_i S_{i-1}+k_ie_i^\top.
\end{aligned}
$$

记 $p_i$ 为第 1 步到第 $i$ 步保留率的乘积。$L_{ij}$ 为第 $j$ 步写完之后到第 $i$ 步的保留率积，$L_{ii}=1$，未来位置取零。计算第 $i$ 步的预测时，本步已经衰减但还没有写入，

$$
\alpha_i S_{i-1}=p_i S_0+
\sum_{j<i} L_{ij} k_je_j^\top.
$$

左乘 $k_i^\top$，可以看出每个旧残差进入预测时要乘上 $L_{ij}(k_i^\top k_j)$。把这些项移到方程左边，

$$
\begin{aligned}
e_i^\top &+\sum_{j<i}
  \underbrace{\beta_i L_{ij}(k_i^\top k_j)}_{H_{ij}}e_j^\top\\
&=\beta_i(v_i^\top-p_i k_i^\top S_0).
\end{aligned}
$$

用的是当前步长 $\beta_i$。旧步长 $\beta_j$ 已经算进 $e_j$，不能再乘一次。

## 两步同键写入的数值核对

取标量 $S_0=1$，两个键都为 1，两步都用 $\alpha=\beta=1/2$。目标依次是 3 和 5。第一步衰减后读到 0.5，写入 $e_1=1.25$，得到 $S_1=1.75$。第二步读到 0.875，写入 $e_2=2.0625$。

直接形成方程时，右边只计入入口的影响，

$$
\begin{bmatrix}
1&0\\
0.25&1
\end{bmatrix}
\begin{bmatrix}e_1\\e_2\end{bmatrix}
=\begin{bmatrix}1.25\\2.375\end{bmatrix}.
$$

右边第二个数是 $\frac12(5-\frac14)$。若忽略第一步写入，就会直接写下 2.375，多写 $0.3125$。左下角的 $0.25$ 恰好把前次写入的这部分影响扣掉。两种算法得到的出口都是 2.9375。

## 下三角求解后的块内读出与出口状态

仍按行排列 $K,V,Q,E$。记 $D_\beta,D_p$ 为步长和前缀保留率组成的对角矩阵。$H$ 只取上式中的严格下三角部分。全部残差满足

$$
(I+H)E=D_\beta(V-D_p K S_0).
$$

对角线全为 1，给定右端就有唯一解。[读者程序](../../../../../examples/language-models/recurrence/chunks.py)把 $H$ 按完整的 $m\times m$ 矩阵存放，对角位置填零。调用 [`solve_triangular`](https://docs.pytorch.org/docs/stable/generated/torch.linalg.solve_triangular.html) 时设置 `unitriangular=True`，求解器直接按对角线全为 1 计算，不读取这些位置。这样无需显式构造 $I+H$，还可以同时处理 $d_v$ 列右端。

得到 $E$，这次就能沿用[块内与块间的分解](./blocks.md)，

$$
\begin{aligned}
Y&=D_p Q S_0+(L\odot QK^\top)E,\\
S_m&=p_m S_0+\sum_{j=1}^m L_{mj}k_je_j^\top.
\end{aligned}
$$

预测旧值时求和到 $j<i$。读出当前输出时已经完成写入，因此 $Y$ 的块内系数**包含对角线**。两处掩码只差一条对角线，却对应两次完全不同的读取。

## 分块预计算怎样分离入口状态

上面的程序要等 $S_0$ 传来才能形成右端。若希望各块提前开始，利用三角求解对右端的线性性，可以先求两组结果，

$$
\begin{aligned}
(I+H)U &= D_\beta V,\\
(I+H)W &= D_\beta D_p K.
\end{aligned}
$$

于是 $E=U-WS_0$。两组预计算都与入口无关。块间真正顺次执行时，只需代入 $S_0$，算读出和出口。这是[并行 DeltaNet](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html)利用一串低秩修正的思路在[带遗忘门的更新](https://arxiv.org/abs/2412.06464v3)中的应用。

沿用两步同键的例子。求解得 $U=(1.5,2.125)^\top$，$W=(0.25,0.0625)^\top$。入口为 1 时，两者相减正好得到前面算出的 1.25 和 2.0625。相比之下，SSD 可以直接提前形成两次写入，因为它们都不需要读旧状态。

<BlockPlan />

把入口设为零，两种算法第一步都写入 1.5。第二步，SSD 直接写入 2.5，Gated DeltaNet 先从衰减后的旧状态读到 0.75，只写入 $\tfrac12(5-0.75)=2.125$。提前解出 $U$ 已经计入了这次扣减。**$U$ 是零入口时的写入残差，得到各行输出还要用查询读取更新后的状态。**

[程序中的 `prepare` 和 `finish`](../../../../../examples/language-models/recurrence/chunks.py)把两组右端拼在一起求解，同一份预计算可以接收不同的入口。在另一组 11 行的非零入口上，[计算记录](../../../../../examples/language-models/recurrence/results/chunks.txt)还比较了所有输出、出口和梯度，三者与逐步递推的最大绝对差都小于 $10^{-15}$。

## WY 表示如何避免展开稠密转移

把 $E=U-WS_0$ 代回出口，可以回答[前缀扫描那一篇](./scan.md)最后留下的问题。用 $D$ 表示将 $L$ 的最后一行排到对角线上得到的矩阵，

$$
\begin{aligned}
S_m&=p_m S_0+K^\top D E\\
&=(p_m I-K^\top D W)S_0\\
&\quad+K^\top D U.
\end{aligned}
$$

由于这对任意入口都成立，括号里的矩阵就是按时间顺序复合的 $F_m\cdots F_1$。若没有遗忘，$p_m=1$ 且 $D=I$，得到 $I-K^\top W$。一串沿键方向的秩一修正被合并成了单位矩阵减去两个窄矩阵的乘积。这是 [DeltaNet 附录 B.1](https://arxiv.org/abs/2406.06484v6) 使用的 WY 表示在本文矩阵朝向下的写法。

即使有遗忘，相对 $p_mI$ 的修正仍然可以写成 $d_k\times m$ 与 $m\times d_k$ 两个矩阵之积，秩至多为 $m$。块长 64、键宽 128 时，这一项的秩至多为 64，整个转移依然可能满秩。计算时先做 $WS_0$，再用残差更新出口，就不必构造每一步的 $128\times128$ 转移矩阵。真正需要保留的是承载内容的状态矩阵。

这里又出现了秩，矩阵的两条轴却都变了。[第 26 章](./duality.md#有限的状态宽度限制了哪一块的秩)数的是多少个独立的**过去输入方向**能影响未来的输出，行列是时间位置。此处 $K^\top D W$ 的两条轴都是**状态坐标**。修正的每一列都在本块的键所张成的空间里，因而秩还受 $\operatorname{rank}K$ 限制。哪怕块很长，所有键都相同时也只沿一个方向修正。其余方向仍能经过 $p_m I$ 传到下一块。

## 源码中的三角求解与尾块填充

在 [Transformers 的 PyTorch 分块实现](https://github.com/huggingface/transformers/blob/v5.5.3/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L259-L311)中，第一次使用 `attn` 时，它从 $-H$ 开始。循环用前面已完成的行更新当前行，最后加上单位矩阵。为什么能得到 $(I+H)^{-1}$？设逆矩阵为 $I+J$。展开 $(I+H)(I+J)=I$，有 $J=-H-HJ$。计算 $J$ 的第 $i$ 行只用到 $J$ 中更早的行，恰好是代码中 `row` 与 `sub` 做的乘加。

随后 `value` 保存 $U$，`k_cumdecay` 保存 $W$，`v_new` 对应 $E$。进入块循环后，变量 `attn` 被重新赋值，这一次才是带对角线的读出系数。代码还提前给 $Q$ 乘了头宽的逆平方根。

[这个实现的默认块长为 64](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L234-L261)。若一段只有 63 行，函数在尾部补一行。补行的 $g=0$ 对应 $\alpha=e^0=1$，$\beta=0$ 使写入量为零。这恰好是扫描中的恒等变换 $(I,0)$。随后丢掉补行的输出，就能同时保留真实各行的读出与正确的出口。

用逐步公式看，如果把**保留率**也补为零，因果性保证前 63 行的读出一个都不会变，传给下一块的矩阵却会被清空。即使只把补行的 $g$ 改为 $-1$，旧矩阵也只剩原来的 $e^{-1}$ 倍。只比较本次返回的有效行会放过这种错误。这里补齐的是递推函数内部的数组，模型实际接收的 token 序列没有增加。

块长固定时，三角系统的大小由块长决定。显式构造逆的普通算法有每块立方量级的工作，实际内核可以用更小的子块和多右端求解。这里的推导解释了哪些计算可以提前、哪些必须等待入口，实际速度仍需在特定形状和设备上测量。
