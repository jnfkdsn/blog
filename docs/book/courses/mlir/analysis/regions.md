---
title: 区域分支的前驱、入口参数与操作结果
description: 对照 cf、scf.if 和 my.scope，找出一条没有 yield 的结果来源。
keywords: RegionBranchOpInterface、RegionBranchPoint、PredecessorState、getEntrySuccessorRegions、scf.if、my.scope
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 区域分支的前驱、入口参数与操作结果

把上一节的两个分支块收进 `scf.if`。这里不再有名叫 `^end` 的块，合流的值变成了一条操作的结果。

```mlir
%p = my.clamp %x bounds(-4, 20) : i32
%r = scf.if %c -> i32 {
  %a = my.clamp %p bounds(-4, 7) : i32
  scf.yield %a : i32
} else {
  scf.yield %p : i32
}
```

两条 `yield` 仍给出和刚才一样的两个来源。但如果据此写一条新规则，“遍历所有 `yield`，合并操作数的事实”，遇到[第十九章的 `my.scope`](../dialect/region-edges.md) 就可能把程序编错。

## 没进区域时，谁交出结果

看 [`@limited`](../../../../../examples/mlir/scalar-compiler/dialect/inputs/join.mlir) 的同一小段。

```mlir
%p = my.clamp %x bounds(-4, 20) : i32
%r = "my.scope"(%p, %c) ({
^bb0(%v: i32):
  %a = my.clamp %v bounds(-4, 7) : i32
  my.yield %a : i32
}) : (i32, i1) -> i32
```

`%c` 是控制条件，`%p` 是传递的数据。这里只有一个 `my.yield`。另一个结果来源是进入这条操作时就有的 `%p`。整个过程有三个对应关系。

| 从哪里出发 | 送出的值 | 接收的位置 |
| --- | --- | --- |
| 父操作选择进入 | `%p` | 区域入口参数 `%v` |
| 区域执行完毕 | `%a` | 父操作结果 `%r` |
| 父操作选择跳过 | `%p` | 父操作结果 `%r` |

从 `@limited` 去掉外层限幅，改用 `%x` 直接进入，就得到 `@join`。若只读 `yield`，两份程序都会得到“至多 7”的结论。执行 `@join(false,120)` 时，`my.scope` 的结果 `%r` 为 120，因此比较为假，函数返回 0。漏掉一条真实来源会让错误的证明成立。

## 两份分析怎样接上这张表

第一步确定到达关系。[`DeadCodeAnalysis`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L382-L439) 在访问区域分支时查询可能的入口后继。后继若是区域，就在其首块之前记录前驱。后继若是父操作的结果，就在父操作之后记录前驱。处理区域终结操作时也会补上相应的关系。记录用 `PredecessorState` 表示，包含已知的前驱操作以及每个前驱对应的接收位置。

第二步传值。[前向稀疏基类](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L252-L313)的 `visitRegionSuccessors` 读取这份记录。前驱是父操作时，问 `getEntrySuccessorOperands`。前驱是区域终结操作时，问其 `getSuccessorOperands`。它要把**送出的操作数**和**接收端的参数或结果**对应起来。后者决定要更新哪几个格，前者决定从哪几个格读取。条件 `%c` 不会因为也是操作数就被当成第二个要传递的整数。

回看 `Forward::visitOperation`，里面没有为 `cf.br`、`scf.if` 或 `my.scope` 各写一条合流规则。`scf.if` 与 `my.scope` 的结果由基类沿这些边求出。在[本组的记录](../../../../../examples/mlir/scalar-compiler/analysis/results/scope.txt)里，`@join` 的左值最终为 `any`，`@limited` 为 `below`。

## 条件明明为真，接口能选出后继吗

把 `@join` 的条件操作数换成位于作用域前的常量 `true`。这次跳过路径确实不可能执行。对照[同一份输入的两个分析位置](../../../../../examples/mlir/scalar-compiler/analysis/results/fixed.txt)。

| 分析看到的控制流 | `@join` 的结果事实 | 后续比较 |
| --- | --- | --- |
| `my.scope` | `any` | 保留 |
| 经 `--my-expand` 展开的 `scf.if` | `below` | 可替换 |

教学方言的 [`getSuccessorRegions`](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp) 根据是否写了 guard 列出可能路径。它采用的[默认入口查询](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/ControlFlowInterfaces.td#L190-L207)并不利用这次传来的布尔常量。[`scf.if` 的入口实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/IR/SCF.cpp#L2177-L2197)却能据此选择一个区域。

展开同时也把限幅换成了整数运算。为排除这一变化的干扰，先看普通 `@join` 在同样展开后的结果。即使分析能识别内部的最小值，只要跳过路径仍在，面对任意 `%x` 就依旧得保留比较。具体语义允许排除哪条边，接口实际向分析公开了哪条边，必须分别查清。
