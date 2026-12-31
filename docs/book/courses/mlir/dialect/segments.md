---
title: 变长操作数的分段与可选参数
description: 从连续的 SSA 操作数恢复输入、权重和可选初值，判别三种不合法的切分。
keywords: Variadic、Optional、AttrSizedOperandSegments、operandSegmentSizes、分段长度
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 变长操作数的分段与可选参数

假设一条操作把输入和权重一一配对，把各对乘积相加，再乘上系数，最后加一个可选的初值。约定所有整数运算都按 32 位回绕，初值缺省为零，系数缺省为一。一个输入和一个权重的例子如下。

```mlir
%a = my.weighted_sum inputs(%x) weights(%w) seed %y
```

这个写法把角色分得很清楚。可是在 `Operation` 里沿着 `getOperands()` 走，只会依次遇到 `%x, %w, %y`。没有一条额外的边告诉我们第二组从哪里开始。

## 操作数总数能否唯一确定各段长度 {#能从总数推回什么}

记输入数为 $i$，权重数为 $w$，初值数为 $s$。目前知道 $i+w+s=3$，$s\in\{0,1\}$。`[1,1,1]` 和 `[1,2,0]` 都是切法。再用语义条件 $i=w$，确实能算出唯一的切法。既然如此，何必存长度？

考虑用户写下 `inputs(%x) weights(%w, %y)` 的情况。这个程序想用两个权重配一个输入，应当报告错误。如果丢掉原分组再按总数重建一个合法解，第二个权重会悄悄变成初值。**我们要能恢复作者写下的分段，才能检查分段是否合法。** 本节先按规范写法，只用括号和可选的初值表达分组。若在字典里再写一份段长，可能连这项前提都会丢失，[本章最后](./assembly.md#原文中的两份上界去了哪里)会重现这个问题。

```tablegen
def WeightedSumOp : Op<My_Dialect, "weighted_sum",
                        [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins Variadic<I32>:$inputs, Variadic<I32>:$weights,
                       Optional<I32>:$seed, DefaultValuedAttr<I32Attr, "1">:$scale);
  // 结果、格式和验证声明见 MyOps.td
}
```

前两段各可有零到多个 i32，第三段有零或一个。`scale` 是属性，不占操作数位置。`AttrSizedOperandSegments` 约定每个操作数段都有长度，包括缺席的段。打印[通用形式](../../../../../examples/mlir/scalar-compiler/dialect/results/groups-generic.mlir)就能找到 `operandSegmentSizes = array<i32: 1, 1, 1>`。

## 取第二组和验证第二组

打开 `MyOps.cpp.inc` 的 `WeightedSumOp::getODSOperandIndexAndLength`。若长度为 $d_0,\ldots,d_{k-1}$，第 $j$ 段起点是 $\sum_{t<j}d_t$，长度是 $d_j$。对于 `[2,2,0]`，权重占用位置 2、3，初值从 4 开始，长度为零。对空段求起点合法，解引用它的第一个元素却没有意义。

把同一份三操作数的通用文本分别改成以下三种切法，[诊断](../../../../../examples/mlir/scalar-compiler/dialect/results/rejected.txt)正好落在三个层次。

| 切分 | 出错原因 |
|---|---|
| `[1,0,1]` | 总数对不上，连整个列表都没有覆盖 |
| `[1,0,2]` | 覆盖完整，`Optional` 却拿到了两个初值 |
| `[1,2,0]` | 每段长度都在各自允许的范围，`WeightedSumOp::verify` 才发现配不成对 |

若几个变长段按定义总是等长，可以考虑 `SameVariadicOperandSize`。本例还有一段独立可选的初值，它不必和输入等长。选择分段方式之前，先看哪些长度确实可以由其余长度决定。
