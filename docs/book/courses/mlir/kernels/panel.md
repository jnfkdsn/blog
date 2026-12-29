---
title: 矩阵乘加的非零初值与 K 余块
description: 从一次可调用的 linalg.matmul 恢复每个输出的初值、贡献次序与最后一块的界限。
keywords: 矩阵乘法、GEMM、linalg.matmul、非零初值、尾块、余块、K 分块
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

<script setup>
import PrefixSum from './PrefixSum.vue'
</script>

# 矩阵乘加的非零初值与 K 余块

在一个矩阵乘法内核里，单看最大的循环常常找不到初值。有人已经在循环外加载了它。末尾也可能只有一条普通的向量乘法，很难一眼看出它处理的是余块。

这一章只取一块 $2\times4$ 的输出，归约长度 $K$ 在调用时给定。两个输入分别是 $2\times K$ 的 $A$ 和 $K\times4$ 的 $B$。第三个数组 $C$ 已经有内容，调用者要在它上面继续累加。沿着左上角那个位置，就能检查四份实现，直到 x86-64 上的读写指令。

## 从 outs 读出要保留的贡献

[对照入口 `plain`](../../../../../examples/mlir/kernels/panel.mlir)的计算只有一行。

```mlir
linalg.matmul ins(%a, %b : memref<2x?xf32>, memref<?x4xf32>)
              outs(%c : memref<2x4xf32>)
```

`outs` 给出目的地，目的地的旧值是否参与计算要看操作定义。在[生成的循环](../../../../../examples/mlir/kernels/results/panel-loops.mlir)里，内层每次读取 `A[i,k]`、`B[k,j]` 和 `C[i,j]`，将乘积加在第三个数上，写回原位。第一次读的是调用者给出的初值 $C^0_{ij}$。若 $K=0$，对照程序连这次读写也省了，调用者仍然得到原来的 $C$。

本实验三个数组彼此不重叠，$C$ 可读可写。对于每个位置，我们要求 $k$ 从小到大，单精度乘法和加法分别舍入。把一次舍入记为 $\operatorname{fl}$，用已消费的项数给部分和编号。

$$
\begin{aligned}
s_{ij}(0)&=C^0_{ij},\\
s_{ij}(t+1)&=\operatorname{fl}\bigl(s_{ij}(t)+
\operatorname{fl}(A_{it}B_{tj})\bigr).
\end{aligned}
$$

这个次序是本章对照[具体循环](../../../../../examples/mlir/kernels/results/panel-loops.mlir)采用的约定。看到其他调度里的 `reduction` 声明，还要查它怎样实现归约以及允许哪种舍入变化。

## 同一项贡献有没有被丢掉或加两遍

取 $K=5$。$C^0_{00}=7$，$A$ 第一行为 $[2,-1,3,1,4]$，$B$ 第一列为 $[1,3,2,-1,5]$。五个乘积依次是 $2,-3,6,-1,20$。用每块两项的安排，应看到

$$
7 \;\longrightarrow\;6\;\longrightarrow\;11\;\longrightarrow\;31.
$$

<PrefixSum />

若把最后一块当成没有执行，结果停在 11。若每块内部都从 7 开始，最后只剩 $7+20=27$。若先分别计算三个含初值的局部和再相加，结果会多两个 7。给初值和尾项分别选容易认出的数，比把两个输入全填 1 更容易定位故障。

## 让块入口接收一个前缀

设块从 $b$ 开始，实际结束位置为 $e=\min(b+2,K)$，区间右端不含在内。要求进入这一块时累加器等于 $s_{ij}(b)$。内层每走一步，按照定义从 $s_{ij}(t)$ 得到 $s_{ij}(t+1)$，退出时便是 $s_{ij}(e)$。只要还有下一块，$e$ 就是它的起点。第一块从零开始，最后一块停在 $K$，由此得到 $s_{ij}(K)$。

这个证明没有把不同块的和重新加括号。若要把不同的 $K$ 区间交给多个工作者独立求和，再合并局部结果，除了分配初值，还要重新讨论[浮点加法的次序](../vectors/rounding.md)。
