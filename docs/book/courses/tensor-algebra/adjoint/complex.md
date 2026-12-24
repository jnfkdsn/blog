---
title: 复数内积与共轭转置
description: 用乘以虚数单位的旋转检验配对等式，区分复线性观察的拉回和伴随。
keywords: 复数、复线性、共轭线性、Hermitian 内积、共轭转置、复数伴随
---

# 复数内积与共轭转置

在复平面上乘以 $\mathrm i$，相当于逆时针转过直角。若把它写成实坐标上的矩阵，就有

$$
\begin{pmatrix}0&-1\\1&0\end{pmatrix}.
$$

标准点积下，转置矩阵让向量顺时针转回直角。改成复数坐标，原映射只剩下一行一列 $[\mathrm i]$。它的转置仍是 $[\mathrm i]$。同一次旋转，为什么改用复数描述就变了方向？

## 复数长度为什么需要共轭

若仍用逐格平方求和，单个 $\mathrm i$ 的长度平方会是 $-1$，甚至非零数组 $(1,\mathrm i)$ 的长度平方会是 0。对复数 $z=a+b\mathrm i$，用共轭 $\bar z=a-b\mathrm i$ 与它相乘，才得到 $a^2+b^2$。

本节约定内积对第一项取共轭，

$$
\langle x,y\rangle=\sum_i\bar x_i y_i=x^*y .
$$

星号放在矩阵或列的右上方时表示**共轭转置**。交换内积两边，结果互为共轭。第一项乘以复数 $c$，结果会乘以 $\bar c$，称为对第一项共轭线性。第二项则仍然线性。

## 直接从配对等式推出伴随

先试一个数，$\langle \mathrm i x,y\rangle=\overline{\mathrm i x}y=\bar x(-\mathrm i y)$。所以伴随要乘 $-\mathrm i$。更一般地，

$$
\begin{aligned}
\langle Mx,y\rangle
 &=\sum_j\overline{\sum_i M_{ji}x_i}\,y_j\\
 &=\sum_i\bar x_i\left(\sum_j\overline{M_{ji}}y_j\right)\\
 &=\langle x,M^*y\rangle .
\end{aligned}
$$

第 $i$ 列收集贡献时，每个乘数都经历了共轭。于是标准复内积下 $M^\dagger=M^*$。若所有元素都是实数，共轭自然没有影响。取标量 $2\mathrm i$ 再试一次，它的伴随乘 $-2\mathrm i$，逆却乘 $-\mathrm i/2$。刚才旋转能够转回原处，靠的是它还保持长度。

## 复线性泛函的系数仍按转置拉回

若给出复线性观察 $\lambda(y)=\sum_j\ell_j y_j$，把 $Mx$ 代入，$x_i$ 的系数依然是 $\sum_jM_{ji}\ell_j$。这一步只有复数乘法和加法，得到的是 $M^{\mathsf T}\ell$。

按本节约定，$x\mapsto\langle x,z\rangle$ 对 $x$ 共轭线性，不能直接拿它充当上一章的复线性观察。要用向量 $z$ 表示复线性观察，可以写成 $x\mapsto\langle z,x\rangle$。系数是 $\bar z$。先将系数按转置拉回，再对结果取共轭以恢复代表向量，得到

$$
\overline{M^{\mathsf T}\bar z}=M^*z .
$$

两条计算路径给出同一个伴随。以后遇到复数公式，先看哪一项取共轭，再看传递的是观察的系数还是代表向量。下面的读取与窗口计算都回到标准实内积。
