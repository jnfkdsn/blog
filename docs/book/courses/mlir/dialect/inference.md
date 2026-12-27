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

`RankedTensorOf<[F32]>` 限定已知阶数和元素类型，并没有限定恰好为二阶。`AddOneOp::verify` 另查阶数。在定义里还能找到 `SameOperandsAndResultType` 和 `InferTypeOpInterface`。前者声明了操作数与结果的同型关系。生成器可以利用这个关系，从输入类型推断结果类型。若有人自己写了一份结果类型，工具又怎样检查它？

打开 `MyOps.cpp.inc`，找只有 `Value input`、不要求调用者另交结果类型的 `AddOneOp::build`。它先把输入加入 `OperationState`，再把当前操作数等信息交给 `inferReturnTypes`。生成的实现检查有第零个操作数，取 `operands[0].getType()` 作为唯一的结果类型。另一种显式传入结果类型的构造器会把调用者给出的类型直接加入状态。走哪种构造路径，都需要对最后的操作做验证。

## 形状兼容为什么还会被拒绝

设输入只知道有四列，结果却写明有八行。简写只留了一个类型位置，没法把这个分歧写出来。换成[第十五章的通用形式](./verification.md)，给输入和输出各写一次类型。让函数不返回张量，以免函数签名也参与判断。

```mlir
func.func @check(%x: tensor<?x4xf32>) {
  %y = "my.add_one"(%x) : (tensor<?x4xf32>) -> tensor<8x4xf32>
  return
}
```

把这段存成 `check.mlir`，执行 `../runs/dialect/course-opt check.mlir`。第一条错误里出现了 `inferred type(s)`。再把两个问号都改成 7，报错变为 `requires the same type`。下面是[六组实测](../../../../../examples/mlir/scalar-compiler/dialect/results/type-pairs.txt)，只列第一维。每一行都同时改形参和操作数的类型。

| 输入 | 声明的结果 | 同型 Trait 的检查 | 推断结果与声明的比较 |
| --- | --- | --- | --- |
| `?` | `?` | 通过 | 相等 |
| 8 | 8 | 通过 | 相等 |
| `?` | 8 | 通过 | 推断为 `?`，不相等 |
| 8 | `?` | 通过 | 推断为 8，不相等 |
| 7 | 8 | 拒绝 | 未执行 |
| 0 | 1 | 拒绝 | 未执行 |

先读 MLIR 20.1.8 的 [verifySameOperandsAndResultType](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Operation.cpp#L1099-L1133)。对这里没有编码的二阶张量，它比较元素类型，再查[形状兼容性](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/TypeUtilities.cpp#L58-L91)。同一轴上两个静态尺寸冲突，检查才会因这一轴失败。0 是一个确定的尺寸。`?` 允许取 8，也允许取 7。因此 7 和 `?` 兼容，`?` 和 8 兼容，7 和 8 却不兼容。仅这一点就足以区分兼容与相等。

再看[推断接口的验证入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/InferTypeOpInterface.cpp#L230-L241)。`verifyInferredResultTypes` 把操作实际声明的结果类型交给 `refineReturnTypes`。在本例采用的[默认实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/InferTypeOpInterface.td#L76-L123)里，它先调用刚才读过的 `inferReturnTypes`，再用 `isCompatibleReturnTypes` 比较两份类型列表。方法名里虽然也有 compatible，这里的默认比较却是 `lhs == rhs`。因此即使显式构造时没走推断那条路，验证时仍会重新推断，要求声明与它严格相等。

这也解释了相反方向的失败。已知八行，写成行数未知，数学上没有夸大我们知道的信息，仍旧违反了这一操作对结果类型的约定。[在使用处显式放宽类型](./refinement-users.md)可以保留操作本身的精度。

做源码对照时还要留意一处自动生成的行为。只从 `AddOneOp` 删掉 `DeclareOpInterfaceMethods<InferTypeOpInterface>`，再用同版 `mlir-tblgen` 生成声明和定义，仍能找到 `InferTypeOpInterface::Trait` 和 `AddOneOp::inferReturnTypes`。沿 [populateTypeInferenceInfo](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/TableGen/Operator.cpp#L366-L404) 读下去，本例有同型约束、固定的结果和一个必有的输入，生成器能自己补入推断接口。要确认工具究竟执行了哪些检查，还得看生成的操作类。

## 两个问号之间没有等号

设某个程序把一张 $3\times4$ 的矩阵裁去第一行。结果是 $2\times4$。如果两者的静态类型都写成 `tensor<?x4xf32>`，它们依然满足同型要求。把裁剪换成逐元素加一，类型没有变化，运行时的行数关系却变了。

从集合看，这个类型允许所有形如 $(m,4)$ 的非负尺寸。说两个值属于同一个集合，没有说它们取了同一个成员。`my.add_one` 的行数相等来自操作的逐位置定义。只有在这个额外事实成立时，才能把对结果行数的查询改成对输入行数的查询。

[实验报告](../../../../../examples/mlir/scalar-compiler/dialect/results/dimensions.txt)里有三种典型情形。`tensor<0x4xf32>` 的第一维已经明确是零。`tensor<?x4xf32>` 只有一维待定。`tensor<?x?xf32>` 也没有承诺矩阵是方阵。`inferReturnTypes` 对三者都能成功。推断成功的标准是取得合法的结果类型，不要求把所有问号消掉。
