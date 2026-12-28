---
title: 矩阵乘加的收缩维与累加过程
description: 从三张索引映射重建矩阵乘加，逐步检查一格的部分和，再改变标量运算检验识别条件。
keywords: linalg.matmul、收缩、矩阵乘法、迭代器、归约轴、contraction、linalg-generalize-named-ops、累加
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import DotCell from './DotCell.vue'
</script>

# 矩阵乘加的收缩维与累加过程

下面是[检查器](../../../../../examples/mlir/tensor-compiler/structured/results/maps.txt)从一条命名操作上取到的三张映射。先盖住操作名。

$$
\begin{aligned}
A:\ (i,j,k)&\mapsto(i,k),\\
B:\ (i,j,k)&\mapsto(k,j),\\
D:\ (i,j,k)&\mapsto(i,j).
\end{aligned}
$$

[迭代器](./iterators.md)依次是 `parallel, parallel, reduction`，A 和 B 是输入，D 是目标。能仅凭这些信息认定它在做矩阵乘法吗？

## 先找共同变化的轴

先在目标上固定一格 $(i,j)$。改变 $k$ 不会改变写入位置，却会同时改变两边读到的数据。左边沿第 $i$ 行走，右边沿第 $j$ 列走。两条轴共用一个 $k$，所以左边有几列，右边就需要几行。

再看 $i$ 和 $j$。只有 A 和 D 共享 $i$，只有 B 和 D 共享 $j$。因而三张表的形状依次是 $M\times K$、$K\times N$、$M\times N$。在矩阵乘法中，$i,j$ 是留在结果中的自由指标，$k$ 是两个输入共同提供、在结果中消失的收缩指标。给所有映射再加一个公共的批次轴，就可以让每个批次独立做一份计算。

还缺一项信息。在同一对位置上取到两个数，应该怎样把它们合成一项贡献？

## 从命名操作读出标量区域

[`@dot`](../../../../../examples/mlir/tensor-compiler/structured/inputs/maps.mlir)中原来的写法只有一行矩阵乘加。目标 `%init` 的内容也参与计算。

```mlir
%c = linalg.matmul ins(%a, %b : tensor<2x2xi32>, tensor<2x3xi32>)
                  outs(%init : tensor<2x3xi32>) -> tensor<2x3xi32>
```

运行 `mlir-opt inputs/maps.mlir --linalg-generalize-named-ops`，在[末尾的 `@dot`](../../../../../examples/mlir/tensor-compiler/structured/results/generic.mlir)里可以看到它作为 `linalg.generic` 的形式。三张映射正是开头那组，标量区域是

```mlir
^bb0(%in: i32, %in_0: i32, %out: i32):
  %1 = arith.muli %in, %in_0 : i32
  %2 = arith.addi %out, %1 : i32
  linalg.yield %2 : i32
```

区域先把两项相乘，再将乘积加到当前的累加值。令 $S_t(i,j)$ 为前 $t$ 项处理完后的数，便得到

$$
\begin{aligned}
S_0(i,j)&=D[i,j],\\
S_{t+1}(i,j)&=S_t(i,j)+A[i,t]B[t,j].
\end{aligned}
$$

右边的 $S_t$ 来自同一格的上一次更新。展开递推式，每一步引入一个乘积，初值只出现一次。处理完 K 项就得到

$$
C[i,j]=D[i,j]+\sum_{k=0}^{K-1} A[i,k]B[k,j].
$$

以下用小整数，所有中间结果均在 `i32` 的有符号范围内。

<DotCell />

先选第 1 行第 0 列。从 8 出发，第一项 $3\times2$ 把累计值变为 14，第二项 $4\times1$ 把它变为 18。把 K 减到 0，A 变成两行零列，B 变成零行三列，结果仍有两行三列。每一格都直接得到 D 中对应的初值。

## 保留所有映射，只换一次运算

把 `arith.muli` 换成 `arith.addi`，其他内容一字不动。第 1 行第 0 列现在等于 $8+(3+2)+(4+1)=18$。居然还和刚才相等。试试第 0 行第 1 列。原程序得到 $6+1\times0+2\times3=12$，修改后也是 $6+(1+0)+(2+3)=12$。换到第 0 行第 0 列，原程序是 $5+1\times2+2\times1=9$，新程序是 $5+(1+2)+(2+1)=11$。

这些巧合正是只抽查一个输出容易碰到的困难。编译器可以直接检查组成计算的操作。[原记录](../../../../../examples/mlir/tensor-compiler/structured/results/maps.txt)与[修改后的记录](../../../../../examples/mlir/tensor-compiler/structured/results/changed.txt)给出的 `bounds`、三条映射和所有 `used` 标记都相同，`contraction` 却从 1 变成了 0。

这里打印的是 [`isaContractionOpInterface` 在 20.1.8 中的识别](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp#L477-L513)。它除了检查输入、目的数目、归约和映射种类，还匹配标量区域支持的运算组合。它支持这里的整数乘后加，把乘法换成加法就不能通过这项检查。这个结果只回答该实现是否认出了它支持的结构。即使识别成功，也还没选定具体矩阵指令、数据布局或累加顺序。
