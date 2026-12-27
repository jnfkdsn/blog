---
title: scf.for 的零轮路径与回传方程
description: 把循环携带值的四条传递关系还原到求解器，区分归纳变量与初始实参。
keywords: scf.for、iter_args、零次执行、循环携带值、非控制流参数、visitNonControlFlowArguments
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# scf.for 的零轮路径与回传方程

下面这段循环每次执行循环体都会把值限制到 7 以内。循环结束以后，用结果和 100 比较，能直接换成真吗？

```mlir
%r = scf.for %i = %zero to %n step %one
    iter_args(%v = %x) -> (i32) {
  %next = my.clamp %v bounds(-4, 7) : i32
  scf.yield %next : i32
}
```

取 `%x = 120`。上限是 1，第一次循环就把它降到 7。上限是 0，根本没有动态的 `%next`，结果直接取 120。第六章用[逐轮求值](../representation/loop-carried-values.md)讲过这件事。现在要找出分析器把“不进循环”的可能性记在了哪里。

## 初值有两个去向，yield 也有两个

[`ForOp::getSuccessorRegions`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/IR/SCF.cpp#L606-L619) 在这份实现里给出两个可能后继。一个是循环体，一个是父操作的结果。这两种后继既适用于进入循环时，也适用于从循环体出来时。

| 来源 | 若执行一轮 | 若离开循环 |
| --- | --- | --- |
| 初次到达 `scf.for` | `%x → %v` | `%x → %r` |
| 执行完 `scf.yield` | `%next → %v` | `%next → %r` |

表里右上角才是防止错误消除的那条边。左下角则会让入口参数受到后来一轮的影响。把两者中的任意一个简化掉，都需要额外的次数证明。

## 把控制流写成两个待求的量

记初始实参的事实为 $I$，循环体入口 `%v` 的事实为 $V$，父操作结果的事实为 $R$，循环体从入口到 `yield` 的转移为 $F$。当四条边都纳入时，有

$$
V=I\sqcup F(V),\qquad R=I\sqcup F(V).
$$

两个右侧在此处相同，两个未知量却服务于不同的位置。$V$ 必须能支撑循环体内所有使用。$R$ 是层外使用者读到的事实。若能证明至少执行一次，结果方程可去掉 $I$ 这一项，入口方程却仍要保留它，因为第一轮还要用初值。

对于 [`@carry`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/loops.mlir)，任意初值给出 $\top$，执行限幅给出 $B$，所以 $R=\top\sqcup B=\top$。`@seeded` 在循环外先把初值限制到 $[-4,20]$，于是 $R=B\sqcup B=B$。这两项与[求解记录](../../../../../examples/mlir/scalar-compiler/analysis/results/loops.txt)一致。试图靠多迭代几轮把 `@carry` 的 $\top$ 变成 $B$ 没有用，零轮输入 120 是一个真实反例。

## 为什么没有把初值交给第零个参数

循环体的入口有两个块参数，顺序为 `%i, %v`。`getEntrySuccessorOperands` 返回的初值列表却只有 `%x`。按整份参数表从零开始配对会把 i32 初值交给 index 归纳变量。

注意前面源码里的 `getRegionIterArgs()`。后继明确列出的是 `%v` 所在的那段参数。[稀疏分析](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L269-L302)取得这段的首位置，本例是 1。控制流只向这一段传值。其余参数交给 `visitNonControlFlowArguments`，我们的分析继承[默认的保守处理](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlow/SparseAnalysis.h#L282-L314)。

要证明 `%i` 落在某个范围，需要利用循环下界、上界、步长和当前路径的语义。仅靠 `iter_args` 的配对，得到的是携带值的流动关系。归纳变量在这里没有对应的传入实参。
