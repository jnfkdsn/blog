---
title: 映射的张量积与 Kronecker 积
description: 将两条轴上的独立线性变换合成一个算子，推导按行和按列展平时两种不同的 Kronecker 矩阵。
keywords: Kronecker 积、克罗内克积、直积、向量化、vec、行优先、列优先、张量积算子
---

# 映射的张量积与 Kronecker 积

对矩阵 $X$，先沿一条轴做线性变换 $A$，再沿另一条轴做线性变换 $B$。如果程序内部把整张表展平，究竟该给它一个 $A\otimes B$，还是一个 $B\otimes A$？

两种写法都在使用同一个想法。我们先不展平，看看各条轴上的动作。

## 两个算子在纯张量上的作用

设 $A:U\to U'$，$B:V\to V'$。对一份由 $u,v$ 产生的表，希望把两边分别变为 $Au,Bv$。也就是要求

$$
(A\otimes B)(u\otimes v)=Au\otimes Bv .
$$

右边固定 $v$ 时对 $u$ 线性，固定 $u$ 时对 $v$ 线性。由泛性质，这个要求在 $U\otimes V$ 上确定了唯一的线性算子，目标是 $U'\otimes V'$。这里 $\otimes$ 左右是两个映射，合起来仍是映射。

对一格为 1 的单点表 $e_j\otimes f_l$，结果在位置 $(i,k)$ 取值 $A_{ij} B_{kl}$。任意表按单点展开，于是

$$
Y_{ik}=\sum_{j,l} A_{ij} X_{jl} B_{kl}.
$$

先按 $j$ 求和得到 $AX$，再按 $l$ 求和，得到 $Y=AXB^{\mathsf T}$。转置来自第二次也用 $B$ 的一行选取数据。右乘时这行必须写在列上。

## 用一对下标确定大矩阵的一列

设 $X$ 有 $m$ 行 $n$ 列，$B$ 有 $q$ 行。按行展平时，输入位置 $(j,l)$ 的序号为 $jn+l$，输出位置 $(i,k)$ 的序号为 $iq+k$。大矩阵在这一行、这一列应当写入 $A_{ij}B_{kl}$。

固定 $i,j$，让 $k,l$ 在各自范围内变化，得到一整块 $A_{ij}B$。按 $A$ 的行列将这些块排起来就是 **Kronecker 积**。因此在行优先约定下，

$$
\operatorname{vec}_{r}(Y)
=(A\otimes B)\operatorname{vec}_{r}(X).
$$

按列展开，先变的是第一个下标。块由 $k,l$ 决定，内部是 $B_{kl}A$，于是

$$
\operatorname{vec}_{c}(Y)
=(B\otimes A)\operatorname{vec}_{c}(X).
$$

两个等式对输入和输出同时换了枚举次序。只交换右边的大矩阵而不改两端的次序，一般就会出错。

## 展平次序与 Kronecker 因子顺序不匹配 {#一个形状检查抓不住的错误}

取非方形输入和两个小变换，

$$
\begin{aligned}
X&=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix},\\
A&=\begin{pmatrix}1&-1\\2&1\end{pmatrix},\\
B&=\begin{pmatrix}1&0&2\\0&1&-1\end{pmatrix}.
\end{aligned}
$$

先做两次矩阵乘得到

$$
\begin{aligned}
AX&=\begin{pmatrix}-3&-3&-3\\6&9&12\end{pmatrix},\\
Y&=\begin{pmatrix}-9&0\\30&-3\end{pmatrix}.
\end{aligned}
$$

$A\otimes B$ 的第一行是 $(1,0,2,-1,0,-2)$。乘按行展平的输入得到 $1+6-4-12=-9$。换成 $B\otimes A$，第一行变成 $(1,-1,0,0,2,-2)$。仍按行输入会得到 $1-2+10-12=-3$。两份大矩阵都是四行六列。只有把输入改成 $(1,4,2,5,3,6)$，后一行才重新算出 $-9$。

在[实验包](../../../../../examples/labs/index.md#tensor-algebra)的 `examples/tensor-algebra/products` 中运行 `python3 maps.py`。[三条计算路径](../../../../../examples/tensor-algebra/products/results/maps.txt)还逐个使用了六个单点输入。它们足以确定整张线性映射。和第 11 章一样，写出大矩阵是为了确认每一列的含义。实际执行时，保留两次小矩阵乘往往能避免存下所有成对系数。
