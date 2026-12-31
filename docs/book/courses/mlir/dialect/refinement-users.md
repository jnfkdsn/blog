---
title: 静态形状细化与函数返回类型的修复
description: 把行数已知为 8 的值交回动态接口，分析 tensor.cast 的方向和适用前提。
keywords: 形状细化、tensor.cast、静态形状、动态形状、函数签名、类型修复
updated: 2026-12-31
pageClass: compact-tables mlir-dialect
---

# 静态形状细化与函数返回类型的修复

假设我们专门编译一个处理八行矩阵的版本。输入已经是 `tensor<8x4xf32>`，`my.add_one` 的结果也随之精确到八行。为了让后面的程序仍然能接在处理任意行数的公共接口上，希望保留原来的返回类型。

```mlir
func.func @specialized(%x: tensor<8x4xf32>) -> tensor<?x4xf32> {
  %y = my.add_one %x : tensor<8x4xf32>
  return %y : tensor<8x4xf32>
}
```

在数学上，每张八行四列的矩阵当然都属于行数不限、列数为四的矩阵集合。可是 `func.return` 的[实际诊断](../../../../../examples/mlir/scalar-compiler/dialect/results/rejected.txt)指出，它收到的操作数类型和函数结果类型不相等。两种集合有包含关系，不代表这一条操作允许隐式的子类型转换。

## 用 tensor.cast 在返回处放宽形状约束 {#把放宽放到需要它的地方}

[可验证的版本](../../../../../examples/mlir/scalar-compiler/dialect/inputs/refine.mlir)保留了内部计算的精确类型，只在出口加上一条操作。

```mlir
%r = tensor.cast %y : tensor<8x4xf32> to tensor<?x4xf32>
return %r : tensor<?x4xf32>
```

`%r` 和 `%y` 表示同一张八行矩阵。`tensor.cast` 改变的是使用者从类型中能读出的信息。它没有要求搬动元素，也没有为返回值指定一份新缓冲区。[缓冲化](../buffers/reuse.md)时才会决定这些张量值使用哪块存储。假如内部还有一个使用者希望据此展开循环，它可以继续使用 `%y`。如果所有调用者都处在这次变换的掌握之中，也可以把精确信息传出函数，同时改调用结果和相应的使用点。这样影响的就不再只有一个出口。

反过来，从动态行数取得精确的 8，需要一个来源。可能是调用接口已经限制了输入，也可能是先在当前路径检查了 `dim(%x,0) == 8`。`tensor.cast` 允许某些静态兼容的写法，并不能替我们建立这个运行时事实。仅凭“两个张量可以广播”也推不出行数为 8。

## 逐条使用边看细化的后果

考虑仍在公共版本里，形参保留动态类型，只想把 `my.add_one` 的结果直接换成静态类型。按照[两层类型检查](./inference.md)，动态行数与 8 兼容，能通过 `SameOperandsAndResultType` 的形状检查。推断接口却仍从动态输入得到 `tensor<?x4xf32>`，与声明的静态结果不相等。即便调用方已经证明行数为 8，也要把这项事实体现到输入的类型上，让操作两端一起细化。随后再逐个检查返回、块参数和其他使用者是否能接收新类型。原地修改某个 `Value` 的类型，不会自动补出这些转换，也不会自动得到行数的证明。

把前面四个动作放到同一个函数中就容易辨认各自的作用。类型推断从输入类型得到能写下的结果类型。形状具体化给出计算行数的表达式。对表达式作判断可以决定哪次调用适合专门版本。进入该版本后，新的精确类型还能沿着某些使用边继续传递，直到需要兼容旧接口为止。

本章实验分开检查了这些局部机制。`@specialized` 直接接收静态参数。[Tensor 方言的 cast 定义](https://mlir.llvm.org/docs/Dialects/TensorOps/#tensorcast-tensorcastop)描述类型之间允许的转换。选择专门版本以及在其他输入上回退，仍然是调用者必须另外解决的问题。
