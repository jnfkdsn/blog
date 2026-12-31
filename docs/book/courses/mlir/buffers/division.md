---
title: 向上整除的有限位宽实现与比较谓词
description: 在最大的无符号 32 位整数上区分两种等价的数学公式，追踪 arith-expand 的选择。
keywords: arith.ceildivui、无符号、整数溢出、向上取整、slt、ult、arith.select
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 向上整除的有限位宽实现与比较谓词

## 一个整数能否装下中间结果

上一节把 `@cover` 的循环展开成了基本块。现在保留每四项一块的规则，只求总块数。这个任务连循环都不需要，却仍要决定怎样把一个标量操作展开成正确的指令。直接算 $\lfloor(n+3)/4\rfloor$ 不就行了？[实验](../../../../../examples/mlir/tensor-compiler/buffers/inputs/scalar.mlir)中，`@tiles` 使用 `arith.ceildivui`，`@naive` 先在 `i32` 上加 3，再做 `arith.divui`。

| n 按无符号解释 | 所需块数 | 先加 3 所得位模式的无符号值 | 再除以 4 |
|---:|---:|---:|---:|
| 0 | 0 | 3 | 0 |
| 5 | 2 | 8 | 2 |
| 4294967292 | 1073741823 | 4294967295 | 1073741823 |
| 4294967295 | 1073741824 | 2 | 0 |

最后一行的加法没有无溢出标志，按 32 位回绕。块数本身装得下，在求它的途中却丢掉了最高位。这就是[实际调用](../../../../../examples/mlir/tensor-compiler/buffers/results/numbers.txt)里一个非空任务被算成零块的原因。

## 从最后一项的下标推导无符号向上整除 {#先拿出第一项}

对 $n>0$，把元素从零编号到 $n-1$。最后一项所在块的编号为 $\lfloor(n-1)/4\rfloor$，总数比编号多一。于是有

$$
\left\lceil \frac n4\right\rceil =
\begin{cases}
0 & n=0,\\
1+\lfloor(n-1)/4\rfloor & n>0.
\end{cases}
$$

减法只在正数的数学分支里需要。看 [`CeilDivUIOpConverter`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp#L39-L60) 与[展开记录](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar-cf.mlir)。编译器却无条件计算了减一、除法、加一，最后才用 `select`。n 为零时，减一得到全 1，除数仍然是 4，这条计算链在这里可以执行。它算出的值没有被选中。若备选项含有不能提前执行的访问，换成 `select` 就必须另证安全性。这里也没有允许除数为零。

## 有符号性属于哪条操作

`i32` 本身没有指定这次比较该怎样解释最高位。同样的 `0xffffffff`，用 `cmpi slt` 与 1 比较时，−1 小于 1。用 `cmpi ult` 时，4294967295 大于 1。[两个函数](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar.ll)最终分别含 `icmp slt` 与 `icmp ult`。

上一节的 `cover` 为什么能混用两类比较？进入循环体以前，归纳变量和上界都在有符号非负范围内。体内的差也在这个范围。因而在那次求最小值时，按无符号比较仍得到所需的次序。这个论证不能把 `cover` 的输入域扩大到整个无符号范围。特别是，本节的极大值只交给计算块数的函数，并没有拿它启动十亿轮循环。
