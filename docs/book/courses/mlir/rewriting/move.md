---
title: 跨区域移动操作时的支配与执行条件
description: 把取负移出 scf.if，分别检查移动处的输入、原来的使用和新增的执行。
keywords: moveOpBefore、支配、插入点、scf.if、控制依赖
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 跨区域移动操作时的支配与执行条件

第九章把一条加法的结果交还给已有值。现在保留一条操作的所有使用，只改变它在程序中的位置。这样甚至不用改一个操作数，程序却可能变成非法的。

[实验函数](../../../../../examples/mlir/scalar-compiler/inputs/distance.mlir)暂时只求第一个输入的绝对值。我们把输入限制在 −4 到 4，以便随后比较两个绝对值的差。

```mlir
%z = arith.constant 0 : i32
%cond = arith.cmpi slt, %x, %z : i32
%a = scf.if %cond -> (i32) {
  %neg = arith.subi %z, %x : i32
  scf.yield %neg : i32
} else {
  scf.yield %x : i32
}
return %a : i32
```

## 移出区域后，操作数和结果还满足支配关系吗 {#从旧位置向外看}

`%neg` 的两个输入在区域外定义。`scf.if` 的区域允许直接引用这些值，这种引用常称为捕获。`%neg` 自己在真分支内定义，只有真分支的 `yield` 直接读它。外面的返回操作读的是 `%a`。即使本次输入为负，两个值也仍有不同的定义。

把取负操作移到 `scf.if` 前，`%z` 和 `%x` 在那里已经可用。再从使用处向上查，`yield` 直接隶属真分支，包含它的 `scf.if` 在取负之后。无论哪一次执行到这个 `yield`，都已经先算出了 `%neg`。这就同时检查了移动点两侧的支配关系。

```sh
runs/build/objects move inputs/distance.mlir
runs/build/objects late inputs/distance.mlir
```

第二条故意失败。把 [moveOpBefore](../../../../../examples/mlir/scalar-compiler/src/objects.cpp) 的第二个参数从 `choice` 换成 `ret`，新的插入点在整个 `scf.if` 之后。虽然它还在 `return` 之前，真分支使用 `%neg` 时已经太迟。诊断 `does not dominate this use` 指向的使用在内部。看见这种错误，先沿着包含关系找到与定义同层的那条操作。

## 移出分支后，哪条路径多执行了取负 {#现在多算了一次什么}

| 输入 | 原来执行的运算 | 外提后执行的运算 | 交出的值 |
|---|---|---|---:|
| −3 | 比较、取负 | 比较、取负 | 3 |
| 4 | 比较 | 比较、取负 | 4 |

普通整数减法在这里总能执行，没有外部可见动作。假侧新增的计算不会改变 `yield` 的选择。若换成 `outside(x)`，所有支配检查仍可以通过，假侧却多出了一次调用。即便只看没有外部调用的算术，也可能有并非处处有定义的除法。第十一章会专门处理这个问题。

移动操作时，`moveOpBefore` 把原对象放到新位置，原结果仍接受原来的使用。`setInsertionPoint` 则设置此后**创建**操作的位置，现有对象一个也不会移动。下一节需要两个相互独立的结果，光挪动原操作已经不够。
