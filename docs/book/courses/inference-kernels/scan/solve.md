---
description: 展开带非零入口的门控残差，求出 U 和 W 的两组右端，恢复块内输出及出口并推导分层三角逆。
keywords: Gated DeltaNet、WY 表示、下三角求解、块矩阵求逆、残差
updated: 2026-12-27
pageClass: compact-tables
---

# Gated DeltaNet 的块内三角求解与入口状态分离

设一个块含 $m$ 行。入口 $S_0$ 还在前块手里，我们已知道本块全部 $K,Q,V,\alpha,\beta$。上一节第二行的例子表明，即使每行的写入量还不能确定，**前一次写入影响后一次预测的系数已经确定了**。

## 未知量是一块实际写入的值

仍记 $p_i=\prod_{r=1}^i\alpha_r$，$D_{ij}=\prod_{r=j+1}^i\alpha_r$，$j>i$ 时置零。把第 $i$ 步衰减后、写入前的状态按来源展开，

$$
P_i=p_i S_0+\sum_{j<i}D_{ij}\, k_jd_j^\top.
$$

将它代入 $d_i^\top=\beta_i(v_i^\top-k_i^\top P_i)$，把已知系数乘未知写入量的项移至左侧，

$$
d_i^\top+\sum_{j<i}\beta_iD_{ij}(k_i^\top k_j)d_j^\top
=\beta_i v_i^\top-\beta_i p_i k_i^\top S_0 .
$$

左边乘的是当前步的 $\beta_i$。第 $j$ 步的步长已经进入 $d_j$，再乘一次就重复衰减。令 $Z$ 的各行为 $d_i^\top$，$E=\operatorname{diag}(\beta)$，$P=\operatorname{diag}(p)$，并将向量按行排入 $K,Q,V$。令

$$
L=I+\operatorname{tril}_{-1}\!\left(E[(KK^\top)\odot D]\right).
$$

严格下三角部分刻画此前的写入，主对角是 1。于是 $LZ=EV-EPKS_0$。每个值通道是一组右端，它们共享同一个 $m\times m$ 系数矩阵。

用上一节同键的两行验算。$L_{21}=1/2$，右端分别是 2 和 2。前代得到 $d_1=2$、$d_2=2-\tfrac12 d_1=1$。若把对角的键内积也塞进 $L-I$，连第一行都解不对。

## 两组右端可以先于入口求解

直接拿上式求解，仍得等 $S_0$。把求解分为

$$
LU=EV,\qquad LW=EPK,\qquad Z=U-WS_0 .
$$

只要把最后一式左乘 $L$ 就能检查它。这里 $U$ 有 $d_v$ 列，$W$ 有 $d_k$ 列。它们只依赖当前块，可以把各块一起交给 GPU。入口到达后，完成一次矩阵乘法与相减就有了全部写入量。在 [FLA 的实现](./fla.md)中这两张表名为 `u`、`w`。

接下来有两个读者。块出口只需要最后的状态。令 $\widehat K=\operatorname{diag}(D_{m,:})K$，

$$
S_m=p_mS_0+\widehat K^\top Z
    =(p_m I-\widehat K^\top W)S_0+\widehat K^\top U.
$$

右边确实是一整个块的仿射摘要。若只为了作用一次，使用左边的 $Z$ 便能避免构造 $d_k\times d_k$ 的稠密乘积。特别在 $m\ll d_k$ 时，$\widehat K^\top W$ 的秩最多只有 $m$。这两个窄矩阵把整块的转移表示成标量衰减加上低秩修正。去掉衰减，转移正好是 $I-K^\top W$，对应[模型课推导的 WY 表示](../../language-models/recurrence/triangular.md#wy-表示如何避免展开稠密转移)。低秩的是修正项，整个转移仍可能满秩。

另一位读者要所有位置的输出。写入后立即用 $q_i$ 查询，得到

$$
O=PQ S_0+\left[(QK^\top)\odot D\right]Z.
$$

这里应包含对角。预测旧值时当前写入尚未发生，读输出时它已经发生。**方程里的严格下三角和输出里的含对角下三角服务于两个不同的时刻。** 把 $Z$ 换成 $V$ 会绕开纠错，换成 $U$ 则会漏掉非零入口引起的那部分纠错。

读[论文第 3.3 节](https://arxiv.org/pdf/2412.06464v3#page=6)时还有一处值得自己验算。该版输出式在 $QK^\top$ 上写作掩码 $M$，若沿用前文普通因果掩码的含义会漏掉衰减。取上例第二行的查询 $q_2=(1,0)^\top$。入口贡献为 1，两行写入分别为 2 和 1。正确输出是 $1+\tfrac12\times2+1=3$，只保留下三角就会得到 4。上式中的 $D$ 同时记录了可见性和衰减，[实际内核](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/common/chunk_o.py#L135-L162)也分别完成这两步。

## 两个半块能否同时求解

逐行前代有 $m$ 步依赖。分开看前后两个半块，其内部的下三角系统可以先独立处理。写成

$$
L=\begin{bmatrix}B&0\\ C&F\end{bmatrix},\qquad
L^{-1}=\begin{bmatrix}
B^{-1}&0\\
-F^{-1}CB^{-1}&F^{-1}
\end{bmatrix}.
$$

这里 $B,F$ 是系数矩阵的对角子块。下半块的右端先减去前半块解经过 $C$ 传来的预测，再应用 $F^{-1}$，所以左下角有负号，左右两个逆的位置也不能调换。两个子逆可以同时生成，随后用矩阵乘法连接。

从 64 行切成两个 32 行问题，再各自切成 16 行的小三角，最底层可直接前代。这样做需要额外乘法和逆矩阵的存储，收益来自重复使用小逆和规则的矩阵运算。对一般的大型线性方程，并不能从这里推出“先求逆总比求解好”。

[delta.py](../../../../../examples/inference-kernels/scan/delta.py) 把最底层缩小到四行。它用分块逆分别生成 $U,W$，收到入口再算 $Z$，另用 `numpy.linalg.solve` 直接解带入口的方程。最后与独立逐行递推核对全部输出和末态。131 行输入既有很小的门也有真正的零，块长取 1、16、32、64、131。分块逆中长度不等的左右子树也参与了测试。

这些等式没有除以任何前缀积。换成设备上更便宜的表示时，需要仔细看[怎样计算区间衰减](./precision.md)。
