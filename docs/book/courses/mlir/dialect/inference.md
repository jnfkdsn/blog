---
title: 结果类型推断能确定哪些形状信息
description: 从两种构造器追到 inferReturnTypes，区分类型相同与运行时尺寸相等。
keywords: InferTypeOpInterface、SameOperandsAndResultType、类型推断、形状推断、动态维、RankedTensorType
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 结果类型推断能确定哪些形状信息

给一张矩阵的每个元素加一。输入类型是 `tensor<?x4xf32>`。我们不知道有多少行，却已经可以填出结果类型。若还要决定给输出分配几个元素，同一个答案就不够了。

这一章会让编译器依次处理三种不同的对象。第一种是编译时就得写进 IR 的类型。第二种是本次执行时才可能知道的尺寸。第三种是一项条件，例如两张矩阵能否一起广播，它可能决定某段计算有没有定义。

## 先给逐元素操作一个精确的约定

[my.add_one](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)只接受二阶 f32 张量，保持所有维度。若输入实际形状为 $(m,n)$，结果也为 $(m,n)$，位置 $(i,j)$ 由输入同一位置的 f32 数加一得到。本章只使用它的形状语义，不展开浮点运算。

```mlir
%y = my.add_one %x : tensor<?x4xf32>
```

`RankedTensorOf<[F32]>` 限定已知阶数和元素类型，并没有限定恰好为二阶。`AddOneOp::verify` 另查阶数。`SameOperandsAndResultType` 要求输入和输出的**类型**完全相同。于是 ODS 有足够的信息为 `InferTypeOpInterface` 生成推断方法。

打开 `MyOps.cpp.inc`，找只有 `Value input`、不要求调用者另交结果类型的 `AddOneOp::build`。它先把输入加入 `OperationState`，再把当前操作数等信息交给 `inferReturnTypes`。生成的实现检查有第零个操作数，取 `operands[0].getType()` 作为唯一的结果类型。另一种显式传入结果类型的构造器会把调用者给出的类型直接加入状态。走哪种构造路径，都需要对最后的操作做验证。

## 两个问号之间没有等号

设某个程序把一张 $3\times4$ 的矩阵裁去第一行。结果是 $2\times4$。如果两者的静态类型都写成 `tensor<?x4xf32>`，它们依然满足同型要求。把裁剪换成逐元素加一，类型没有变化，运行时的行数关系却变了。

从集合看，这个类型允许所有形如 $(m,4)$ 的非负尺寸。说两个值属于同一个集合，没有说它们取了同一个成员。`my.add_one` 的行数相等来自操作的逐位置定义。只有在这个额外事实成立时，才能把对结果行数的查询改成对输入行数的查询。

[实验报告](../../../../../examples/mlir/scalar-compiler/dialect/results/dimensions.txt)里有三种典型情形。`tensor<0x4xf32>` 的第一维已经明确是零。`tensor<?x4xf32>` 只有一维待定。`tensor<?x?xf32>` 也没有承诺矩阵是方阵。`inferReturnTypes` 对三者都能成功。推断成功的标准是取得合法的结果类型，不要求把所有问号消掉。
