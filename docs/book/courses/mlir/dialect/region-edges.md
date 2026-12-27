---
title: RegionBranchOpInterface 的控制流边与传值
description: 把区域入口、终结操作和跳过路径上的值配对，推导合流后的可用上界。
keywords: RegionBranchPoint、RegionSuccessor、RegionBranchTerminatorOpInterface、ReturnLike、区域控制流、前驱
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# RegionBranchOpInterface 的控制流边与传值

把 `my.scope` 的区域体改成对入口参数做 `my.clamp`，范围为 $[-4,7]$。外面用作用域的结果与 100 作有符号小于比较。只看区域末尾的 `my.yield`，很容易觉得比较一定成立。把条件设为假、输入设为 120，结果却是 120。

缺的那条路径没有写在任何块尾的跳转里。它从执行父操作之前直接走到取父操作结果的时候。

## 把父操作也当成一个分支点

[接口定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/ControlFlowInterfaces.td)给 `RegionBranchPoint` 两类位置，父操作和内部的某个区域。父操作作为出发点表示刚要开始执行它，作为目的地表示结束执行、交付结果。因此 `parent → parent` 表示跳过内部区域，不会造成无限自循环。

| 起点 → 目的地 | 谁提供出发值 | 接收它的值 |
|---|---|---|
| parent → body | `my.scope` 的 `%x` | 入口块参数 `%v` |
| body → parent | `my.yield` 的操作数 | 父操作结果 `%r` |
| parent → parent | `my.scope` 的 `%x` | 父操作结果 `%r` |

[ScopeOp::getSuccessorRegions](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)在父操作处列出区域入口，存在条件操作数时再列出直接出口。从区域出来时只列出返回父操作。这里问的是可能的后继。即使把条件写成常量真，这个实现也没有利用常量排除另一条边。分析可以另行利用已知的条件信息。

## 为什么还要问终结操作

`RegionSuccessor::getSuccessorInputs` 给出目的端接收值的位置。要知道从哪里取值，还要按出发点选择查询。若从父操作出发，就问 `getEntrySuccessorOperands`。我们只返回第一个操作数，第二个 i1 控制是否进入，没有任何一个块参数用来接收它。

若从区域出来，具体传哪个值取决于结束执行的那条终结操作。`my.yield` 使用 `ReturnLike` 提供相应的终结操作接口，转交自己的操作数。[报告代码](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)的 `edges` 函数对本例的单块区域分别做两次查询。对照[输出](../../../../../examples/mlir/scalar-compiler/dialect/results/edges.txt)，有条件版本多出一行 `parent -> parent send=1 receive=1`。这也解释了上一章入口参数多一个时为什么能诊断。

## 沿所有入边推一个上界

记输入的已知上界为 $B$。执行区域时，结果上界为 7。跳过时，上界为 $B$。两条边都可能到达，取 $\max(7,B)$ 就覆盖了所有结果。若 $B=20$，虽然不能再声称结果至多为 7，仍然可以消去与 100 的比较。若输入没有更强的保证，$B$ 只能先取有符号 i32 的最大值。少列一条边可能错算，多列一条不可能走的边则可能错失证明。

`--my-use-bound` 目前不会做这段推导。它只查比较左边的直接定义，`my.scope` 并没有一个与输入无关的窄上界。第 22–26 章要研究的正是如何把入口已有的事实沿这些边传递，合并，再在使用处取得它们。

[对照程序](../../../../../examples/mlir/scalar-compiler/dialect/inputs/join.mlir)把这两种入口放在一起。`@join` 直接传入 120，条件假、真分别[返回 0 和 1](../../../../../examples/mlir/scalar-compiler/dialect/results/join.txt)。`@limited` 先把同一个 120 限制到 $[-4,20]$ 再传进去，两种条件都返回 1。运行 `"$opt" inputs/join.mlir --my-use-bound` 会看见两处比较都还在。第一处的保留有具体反例支持，第二处则留下了本可以利用的事实。
