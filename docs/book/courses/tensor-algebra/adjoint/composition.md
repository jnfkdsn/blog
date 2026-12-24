---
title: 伴随的复合、正交与换基
description: 从配对等式证明反序复合，找出被伴随消去的方向，区分换坐标与更换内积。
keywords: 伴随映射、反序复合、正交补、零空间、斜基、双边矩阵乘法、Frobenius 配对
---

# 伴随的复合、正交与换基

对一段由多个算子组成的计算，若每个算子都已实现伴随，能否直接把它们接起来？先考虑两步 $V\xrightarrow{A}W\xrightarrow{B}Z$。要把最终的 $y$ 与整个结果配对，可以在中间空间停一下。

$$
\begin{aligned}
\langle B(Ax),y\rangle_Z
 &=\langle Ax,B^\dagger y\rangle_W\\
 &=\langle x,A^\dagger(B^\dagger y)\rangle_V .
\end{aligned}
$$

根据代表向量的唯一性，$(BA)^\dagger=A^\dagger B^\dagger$。第一行右边和第二行左边衔接的条件容易漏掉。计算 $B^\dagger$ 时给 $W$ 用的内积，必须和计算 $A^\dagger$ 时给 $W$ 用的相同。若一边用普通点积，另一边用加权点积，就需先将同一个中间观察换算成另一种代表。

## 双边矩阵乘法的伴随

设一个算子将整张表变成 $LXR$，$L,R$ 固定，输入和输出都用 Frobenius 内积。逐格收集 $X_{ij}$ 的系数，

$$
\begin{aligned}
&\langle LXR,Y\rangle_F\\
&=\sum_{p,q}\left(\sum_{i,j}L_{pi}X_{ij}R_{jq}\right)Y_{pq}\\
&=\sum_{i,j}X_{ij}\left(\sum_{p,q}L_{pi}Y_{pq}R_{jq}\right)\\
&=\langle X,L^{\mathsf T}YR^{\mathsf T}\rangle_F .
\end{aligned}
$$

可以先算 $YR^{\mathsf T}$，再左乘 $L^{\mathsf T}$。若原来先左乘、后右乘，这恰好倒过来执行两个伴随。两个矩阵仍然各自在原来那一侧乘。反序说的是**函数调用的顺序**。它没有要求把一个对行做变换的算子移到列上去。

## 伴随的核与像的正交补

哪些 $y$ 会在返回途中完全消失？若 $A^\dagger y=0$，它与每个 $x$ 配对都得零。于是 $y$ 与每个 $Ax$ 也正交。反过来，若 $y$ 与所有 $Ax$ 正交，就有

$$
\langle x,A^\dagger y\rangle_V=0
\quad\text{对所有 }x .
$$

特别地，可以取 $x=A^\dagger y$。内积给出的长度平方为零，向量本身只能是零。把与集合 $S$ 中所有向量都正交的向量组成的空间记为 $S^\perp$，就得到

$$
\ker A^\dagger=(\operatorname{im}A)^\perp .
$$

例如标准点积下，$(-1,0,1)$ 与每个 $(a,b,a)$ 都正交。给读数叠加这份误差，伴随的结果完全不变。下一章要利用这一点，把读数分解为能由输入产生的部分和剩余的误差。

## 换基时内积矩阵也要换

上一节改变权重，选用了另一种衡量长度的方法。现在**保持原来的长度和夹角**，只把两端坐标写成 $x=Px'$ 和 $y=Qy'$。把同一内积的两个参数都代换，得到

$$
G'_V=P^{\mathsf T}G_VP,\quad
G'_W=Q^{\mathsf T}G_WQ .
$$

在新坐标中计算时，$M'=Q^{-1}MP$。将三式代入伴随公式，$Q^{-\mathsf T}Q^{\mathsf T}$ 和 $P^{-\mathsf T}P^{\mathsf T}$ 分别抵消，留下

$$
(M')^\dagger=P^{-1}M^\dagger Q .
$$

这里 $P^{-\mathsf T}$ 表示 $(P^{-1})^{\mathsf T}$。结果正是把旧的伴随当作从 $W$ 到 $V$ 的映射，按普通换基规则重写。

例如把水平位移看成从平面到实数的映射。旧矩阵是 $(1,0)$ 这一行，新矩阵是 $(1,1)$。取输出端的数 1。沿用原来的几何，斜基下要解 $G'z=(1,1)^{\mathsf T}$，得到 $(1,0)$，依然指向水平。若未经换算就用新矩阵的转置，得到的新坐标 $(1,1)$ 指向原平面里的 $(2,1)$。这样做等于宣布两条新轴垂直而且等长，悄悄更换了内积。
