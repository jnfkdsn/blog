---
title: 区域结果转换与条件执行的保持
description: 对照 scf.if 换结果类型和 my.scope 换控制结构，沿两条路径追踪输入及出口。
keywords: SCF、scf.if、scf.yield、my.scope、inlineBlockBefore、区域转换
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 区域结果转换与条件执行的保持

相同的选择还可以写成区域。[`@pick`](../../../../../examples/mlir/scalar-compiler/conversion/inputs/range.mlir) 与上一节的 `@choose` 计算相同的结果。去掉了调用和中间的块参数，传值的约束仍在。

```mlir
%v = scf.if %c -> (!R) {
  scf.yield %p : !R
} else {
  %n = arith.constant 2 : i32
  %s = my.limit %n bounds(#my.bounds<-4, 7>) : !R
  scf.yield %s : !R
}
```

## 在 scf.if 里换表示

汇合点现在写在 `scf.if` 的结果列表。旧 `%v` 会被一个新的 `i32` 结果代表。两条 `scf.yield` 都要按相同的顺序交出 `i32`。真分支读的是外部的值，假分支读的是本地计算，定义位置与上节一一对应。

本工程用 `scf::populateSCFStructuralTypeConversionTarget` 给出动态判断，`scf::populateSCFStructuralTypeConversions` 加入模式。只保留前者，转换就会报告 `scf.if` 无法合法化。看 [ConvertIfOpTypes 和 ConvertYieldOpTypes](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/Transforms/StructuralTypeConversions.cpp#L142-L210)，可以分别找到创建带新结果的父操作、转移原区域和重写出口的代码。框架无需先把程序铺成普通 CFG 才能做这件事。

## 在 my.scope 里换控制结构

再把问题倒过来。[第 19 章的两个函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/join.mlir)始终在传 `i32`，但 `my.scope` 整个操作必须消失。它在条件成立时执行一次主体，把输入绑定给主体参数。条件不成立时不执行主体，直接交出输入。

因此 `LowerScope` 创建有两个区域的 `scf.if`。真分支接收原主体，假分支直接 `yield` 输入。没有显式条件时使用真常量。关键的移动是

```cpp
rw.inlineBlockBefore(&op.getBody().front(), dest, dest->end(), a.getInput());
```

`dest` 是新真分支的块。旧主体入口参数的每个使用点都应读传入的值，最后一个实参提供了这份绑定。旧 `my.yield` 移入新父操作后，由 `LowerYield` 换成 `scf.yield`。把整个主体搬到 `if` 之前再用 `select` 选值，对含调用的主体就会多执行原本不该发生的调用。

## 保留旁路，才能复用此前的证明

[转换后的两个函数](../../../../../examples/mlir/scalar-compiler/conversion/results/scope-fast.mlir)都能看到假分支直接交出输入。在 `@join` 中它可能交出 120，末尾的小于 100 仍要判断。在 `@limited` 中传给主体之前已经限到 20，旁路也满足条件，分析才有依据把结果换成真。只对照主体里那次限幅，两者几乎一样。沿着出口再走一次，就能看见区别。
