---
order: 30
title: Shape 计算、约束与 Witness
updated: 2026-11-24
---

# Shape 计算、约束与 Witness

Tensor类型中的问号说明某个尺寸在编译时未知，却没有告诉程序怎样计算输出形状，也没有保证两个动态输入一定能广播。Shape方言把尺寸计算与条件表示为IR，使编译器能够折叠静态事实，并把剩余条件转换为运行时检查。

本章只追踪广播这一项任务：输入形状[2,1]与[3]得到[2,3]；若尺寸来自运行时，先建立可广播条件，再让依赖它的计算继续。

## 1. Shape 本身也能成为 SSA 值

```text
%a = shape.const_shape [2, 1] : tensor<2xindex>
%b = shape.const_shape [3] : tensor<1xindex>
%r = shape.broadcast %a, %b
    : tensor<2xindex>, tensor<1xindex> -> tensor<2xindex>
```

这里 `tensor<2xindex>` 保存两个尺寸。广播从末维对齐：1 与 3 可以扩展成 3，前面的 2 保留，因此 r 保存 `[2,3]`。

固定版本canonicalize将其折叠为一条shape.const_shape [2,3]。这个过程没有分配一个2×3的数据结果，只计算了后续数据操作需要的尺寸。

Shape 还提供 `!shape.shape` 和 `!shape.size` 等类型，用于表达包括错误状态在内的形状信息。选择 extent tensor 或这些专用类型，也会影响后续可用的转换路径。

## 2. 未知尺寸需要条件

对于`tensor<?x?xf32>`与`tensor<?xf32>`，可先取得形状：

```text
%as = shape.shape_of %a : tensor<?x?xf32> -> tensor<2xindex>
%bs = shape.shape_of %b : tensor<?xf32> -> tensor<1xindex>
%w = shape.cstr_broadcastable %as, %bs
    : tensor<2xindex>, tensor<1xindex>
```

结果 w 的类型为 `!shape.witness`，用于连接形状约束与依赖它的计算。cstr 操作表达需要满足的要求，后续计算通过 witness 使用这个事实。

当输入换回[2,1]与[3]，同一约束可折叠为shape.const_witness true，因为编译器已经确认条件。

## 3. 依赖事实的区域

依赖w的计算放入shape.assuming：

```text
%r = shape.assuming %w -> (tensor<?xindex>) {
  %s = shape.broadcast %as, %bs
      : tensor<2xindex>, tensor<1xindex> -> tensor<?xindex>
  shape.assuming_yield %s : tensor<?xindex>
}
```

这个区域在形状约束成立的前提下计算。lowering 需要把约束落实为运行时检查、静态证明或项目明确保证的条件，再消去相应的中间表示。

这里沿用 Region 的传值协议：yield 将内部的 shape 值交给父操作结果，供外部继续使用。

## 4. 从约束到明确检查

实际运行convert-shape-constraints并canonicalize后，动态主例出现：

```text
%ok = shape.is_broadcastable %as, %bs
    : tensor<2xindex>, tensor<1xindex>
cf.assert %ok, "required broadcastable shapes"
%r = shape.broadcast %as, %bs
    : tensor<2xindex>, tensor<1xindex> -> tensor<2xindex>
```

现在 is_broadcastable 产生 i1，cf.assert 执行断言，assuming 可以消去。后续还需要继续降低输出中剩余的 shape 操作。

消去 witness 前，需要先证明或检查它代表的条件。直接将未知约束替换为 true，会让尺寸不兼容的输入进入后续计算。

## 5. Verifier 与运行时合法性

将静态输入改为 `[2,2]` 与 `[3]` 时，两者无法广播。在本例使用的版本中，解析和 canonicalize 会保留这项约束，等待后续检查或消解。

检查完整的形状处理路径时，要追踪约束最终如何落实：已由静态分析证明，还是生成运行时断言；条件失败时，程序又如何报告错误。

[类型与形状推导](../../compiler/ir_definition/type_shape_inference)中的 InferType 和 Reify 让操作向消费者提供结果类型或尺寸。Shape 方言进一步将形状计算和约束组织为 IR。项目可以按需要使用这些接口、Shape 操作，或自己的形状表示。

## 依据与实践

固定来源：[Shape设计](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Dialects/ShapeDialect.md)、[ShapeOps](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Shape/IR/ShapeOps.td)、[约束转换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/ShapeToStandard/ConvertShapeConstraints.cpp)。

[25 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/25-domain-extensions)核对[2,3]折叠、true witness、动态cf.assert和不兼容条件保留；未执行动态失败输入。有限练习：给定[M,1]和[N]，列出可静态确认的事实，再与[M,K]和[N]比较。
