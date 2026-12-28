---
title: scf.parallel 的归约、私有部分和与合并次序
description: 从带初值的整数求和推导私有化实现，再用浮点舍入检验改变归约树的条件。
keywords: scf.parallel、scf.reduce、归约树、私有化、结合律、交换律、浮点重排
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# scf.parallel 的归约、私有部分和与合并次序

让几个执行者并行计算同一格 C，每人负责不同的 k。它们读取的乘积可以完全独立，最后仍得把所有贡献汇合到一个结果。让每个人直接读 C、加上自己的贡献、再写回，行吗？

设初值为 5，两份贡献为 2 和 3。两人同时读到 5，各算出 7 和 8，后写的值覆盖先写的值。即使每次读写本身都完整，最后也得不到 10。对照 [`scf.parallel` 的约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L779-L813)，有数据竞争的执行行为未定义。上面只是帮助理解丢失更新的交错，不能拿它预测竞争程序的全部结果。

## 每轮交贡献，整个操作交结果

[四项求和](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/sum.mlir)先不涉及矩阵。四轮分别产生 0、1、2、3，初值为 5。把循环体和结尾展开来看。

```mlir
%s = scf.parallel (%i) = (%lo) to (%hi) step (%one) init (%d) -> i32 {
  %item = arith.index_cast %i : index to i32
  scf.reduce(%item : i32) {
  ^bb0(%a: i32, %b: i32):
    %v = arith.addi %a, %b : i32
    scf.reduce.return %v : i32
  }
}
```

`%item` 是一次迭代的贡献。`%a` 与 `%b` 是一次二元合并的实参，可能已经代表多项之和。循环体没有接到“上一轮算到哪里”的参数。结果 `%s` 来自整个并行操作，将初值与所有贡献合起来，得到 11。

## 私有化为什么从零开始

设各执行者分到的索引集合为 $K_t$，彼此不交，并集为完整的 K 轴。每人维护自己的局部和 $p_t$，更新过程不与其他人共享可写格子。最后只交出 $p_t$。

$$
p_t=\sum_{k\in K_t}x_k,\qquad
y=D+\sum_t p_t.
$$

没有领到任务的人交 0。若每个人都把自己的初始值设成 D，就会把同一个 D 算进多份局部和。只有一个执行者拿 D、其他人拿零也可行，但必须照顾整个域为空时的结果。私有化是可用的实现方案，`scf.reduce` 没有要求物理上一定为每个执行者开辟一份数组。

## 能否换一棵归约树

[归约次序没有固定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L877-L899)。结合律让我们改变括号，交换律让我们重排贡献。对于没有额外溢出承诺的 i32 加法，按模 $2^{32}$ 理解，两条性质都成立。驱动将这个例子[降到串行 CPU 代码](../../../../../examples/mlir/tensor-compiler/scheduling/results/local.txt)，得到 11。串行结果只是其中一次核对。

对严格逐次舍入的浮点语义，换树可能改变结果。取 FP32，按最近舍入、平局取偶数。先算 $2^{24}+1$，恰在相邻可表示数中间，舍回 $2^{24}$。再加 $-2^{24}$ 得到 0。先让两个大数相消，再加 1，却得到 1。若原程序承诺严格的串行累加顺序，就不能仅凭加法的实数性质选择任意合并树。

下一节仍有很多执行者，但它们各交付结果张量中互不相交的部分。那时要证明的是谁拥有哪个位置，已经用不上这里的二元加法。
