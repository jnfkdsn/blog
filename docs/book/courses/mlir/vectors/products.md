---
title: 矩阵乘法向量化后的乘积与归约轴
description: 从一块 2×3 输出推到 2×3×4 个乘积位置，解释三种输入形状和空归约。
keywords: vector.multi_reduction、向量收缩、Linalg、初值、归约维、向量化、矩阵乘法向量化
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Volume from './Volume.vue'
</script>

# 矩阵乘法向量化后的乘积与归约轴

给 2×3 的块逐项加偏置，加法的两个输入可以扩成一样大的两张表。若想照样做矩阵乘法，第一件事就有些奇怪了。A 的块是 2×4，B 的块是 4×3。把它们都扩到 2×3，几乎肯定会丢掉乘积。

[向量化器给出的答案](../../../../../examples/mlir/tensor-compiler/vectors/results/blocks.mlir)是把两者都读成 `vector<2x3x4xi32>`。要理解这 24 个位置，先暂时忘掉存储中两张矩阵的形状。

## 每一项乘法都有三个坐标

在第 50 章保留完整乘法的程序中，[这份调度](../../../../../examples/mlir/tensor-compiler/vectors/schedules/blocks.mlir)把 `linalg.matmul` 的三个迭代轴按 2、3、4 分块。给一块的起点取名 $(r,c,s)$，块内的坐标记作 $(u,v,t)$。其中 $t$ 沿归约轴移动。

$$
P[u,v,t]=A[r+u,s+t]\ B[s+t,c+v].
$$

暂时假设这块完整。固定 $u,t$，让 v 从 0 走到 2，左因子相同。固定 $t,v$，让 u 从 0 走到 1，右因子相同。只要把相同因子放到它所参加的每一项乘法中，就能用逐元素乘法产生 P。

图中每一张表固定一个 t。先看完整块，再缩小有效行数 h、列数 w 或归约长度 d，观察同一项输入还要参与哪些乘法。

<Volume />

[第一次生成的两个传送](../../../../../examples/mlir/tensor-compiler/vectors/results/operands.mlir)正好实现了这一点。每个传送的起点在已经切出的局部张量上，两个起点下标都为零。不要把全局偏移再加一遍。

| 来源 | 来源轴到向量轴的映射 | 在 $(u,v,t)$ 得到的值 |
|---|---|---|
| 局部 A | `(i,k) -> (i,0,k)` | $A_{\rm tile}[u,t]$ |
| 局部 B | `(k,j) -> (0,j,k)` | $B_{\rm tile}[t,v]$ |

A 在中间轴广播，B 既换轴又广播。8 个 A 元素各用 3 次，12 个 B 元素各用 2 次，正好各提供 24 个因子。这是值之间的关系，不能据此数出机器读取内存的次数。

## 归约维度怎样从结果里消失

把初始部分和记为 S。略去尾部掩码时，核心可写成

```mlir
%p = arith.muli %a, %b : vector<2x3x4xi32>
%next = vector.multi_reduction <add>, %p, %acc [2]
    : vector<2x3x4xi32> to vector<2x3xi32>
```

`[2]` 选择从 0 编号的第 2 维，即 t。每个 $(u,v)$ 收到原有的 $S[u,v]$ 和四项乘积。固定 u、v 才把 t 的变化合到一起，所以结果留下两维。若沿维度 1 求和，形状会变为 2×4，合并的是不同输出列的贡献。

[通用向量化实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L603-L620)从迭代器声明取得归约维度，再根据区域中的合并操作选择归约种类。这里用到了第 36 章讲的两份信息。索引映射决定乘法读到哪些数，归约声明与区域体共同决定它们怎样组成结果。

## 一个 K 块只能完成一段累加

若 $K=5$，块起点 s 先取 0，再取 4。第一次从 D 取初值，第二次必须接收已经算进前四项的结果。对每个有效输出，进入块 s 时的不变式为

$$
S[u,v]=D_{r+u,c+v}
+\sum_{0\le k<s} A_{r+u,k}B_{k,c+v}.
$$

令 $d=\min(4,K-s)$。本次只应加入 $0\le t<d$ 的贡献，因而离开时右边的上界可换成 $s+d$。在实际程序中，A 的读掩码由 h、d 决定，B 的由 d、w 决定。归约本身还有一份 2×3×4 的掩码，条件是 $u<h,\ v<w,\ t<d$ 同时成立。把图中的 d 调到 1，只有第一张表里还有有效项。`arith.muli` 仍给出 24 个乘积位置，只有被选中的那些参与累加。初值的读取和结果的写回都只看 h、w。

当 K 为零，最内层循环一次也不执行，循环结果就是传入的初值。把 D 放在循环体中临时初始化，会同时遇到两个问题。非空时可能反复重置，空时根本没有初始化的机会。
