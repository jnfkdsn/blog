---
title: TOSA 逐元素加法的形状与广播规则
description: 从两张表相加推导哪些形状可以配对，以及每个结果元素应当读取哪里。
keywords: TOSA、tosa.add、逐元素运算、广播、形状推导、Main Inference
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# TOSA 逐元素加法的形状与广播规则

给一张表的每列加一笔固定的偏置，写六次加法就能算出结果。

$$
\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
+
\begin{bmatrix}10&20&30\end{bmatrix}
\ \longrightarrow\
\begin{bmatrix}11&22&33\\14&25&36\end{bmatrix}.
$$

把这项计算交给另一个编译器，要不要把第二个操作数也写成两行？如果只给一行，它怎么知道 30 还要再用一次？

图方言提供了一种办法。发送方和接收方约定一组操作，每种操作规定允许哪些输入、产生怎样的结果。图里只写一次操作，接收方据此恢复全部计算。TOSA（Tensor Operator Set Architecture）就定义了这样一组张量操作。下面读 MLIR 20.1.8 里的 [`tosa.add` 定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tosa/IR/TosaOps.td#L483-L512)。

```mlir
%s = tosa.add %a, %b
    : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
```

这条指令既没有行号，也没有循环。我们要从操作的定义和类型里把两者推出来。接下来再把同一个问题交给 Linalg 的分块算法和另一套图表示，看它们分别需要读懂什么。

## 广播轴的输出长度与输入坐标 {#一个轴上有两件事要决定}

本版 `tosa.add` 要求输入和输出同阶，元素类型也要相同。对已知形状，[张量约束](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tosa/IR/TosaTypesBase.td#L92-L101)还要求各轴长度为正。设两个输入在某一轴上的长度为 $a,b$。先确定能否得到共同的长度 $d$。相等就沿用原长度。其中一个为 1 就取另一个的长度。两条都不满足，这个轴无法配对。逐轴应用便得到结果形状。

然后才是**从结果坐标回到输入坐标**。若结果沿这一轴取第 $k$ 项，长度为 $a$ 的输入读

$$
\pi_a(k)=
\begin{cases}
0 & a=1,\\
k & a=d\ne 1.
\end{cases}
$$

第一种情况只有一项可读。第二种情况与结果等长，$0\le k<d$ 也保证了输入不越界。两边各自用自己的长度做判断。于是结果形状相同的三个加法，取数规律可以完全不同。

| [源函数](../../../../../examples/mlir/domains/broadcast.mlir) | 输入形状 | 结果 $(1,2)$ 读 A | 读 B |
|---|---|---|---|
| `pair` | $2\times3$ 与 $2\times3$ | $(1,2)$ | $(1,2)$ |
| `bias` | $2\times3$ 与 $1\times3$ | $(1,2)$ | $(0,2)$ |
| `outer` | $2\times1$ 与 $1\times3$ | $(1,0)$ | $(0,2)$ |

第三行尤其有用。两个输入都没有六个元素，每个输入却都能为六个结果提供数值。也没有哪一边完整地给出了输出形状。若用第一个输入的范围生成循环，程序只会算一列。

## 什么条件由工具检查

第 20 章的 [Shape 判断](../dialect/witness.md)允许 0 和 1 广播得到 0，也能把缺少的高位轴视为长度 1。这里的操作有额外限制。把 `0×3` 与 `1×3` 交给它，第一张表的类型就过不了验证。把 `2×3` 与一维的 `3` 交给它，又会因阶数不同被拒绝。这个区别解释了为什么本例把一条向量明确写成一行。

把第二个输入换成 `4×3`，第一个仍为 `2×3`。两边行数都大于 1，也不相等。直接运行随书构建的 `mlir-opt`，操作验证就会报告广播形状不兼容。结果类型里即便写死了 `2×3`，也无法替输入决定应当丢掉哪两行。

再换回完全合法的 `bias`。这次增加 `--tosa-validate`，却会看见 `f32` 不符合选定的 profile。这里的 profile 指约定支持的一组能力。[这个版本的检查器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Tosa/Transforms/TosaValidation.cpp#L522-L535)检查浮点类型时要求启用 Main Inference。显式传 `--tosa-validate=profile=mi` 后，[四个输入函数通过了这项检查](../../../../../examples/mlir/domains/results/graph.txt)。这也解释了为什么只报“验证成功”很难复现实验，必须知道启用了哪些检查。

还有一项不能从形状推出。输入是 `f32`，逐点运算也应是对应的浮点加法。上方的小整数都能精确表示，改用截成整数再相加的错误实现也可能得到同一张表。下一节会同时检查**每次取哪两个数，以及对这两个数做什么运算**。
