---
order: 60
title: 结果类型推导与运行时形状
updated: 2026-11-24
---

# 结果类型推导与运行时形状

查询 `my.add_one` 的结果长度时，可以利用结果与输入同形状的关系，直接查询输入尺寸。本章沿这项简化区分结果类型推导与运行时尺寸计算，再说明通用变换怎样使用它们。

## 1. 一个动态维度的两个问题

沿用[自定义 Bufferization](../memory/custom_operations)中的逐元素操作。输入和 init 都是一维 f32 Tensor，运行时长度必须相同：

```mlir
%r = my.add_one %input outs(%init) : tensor<?xf32>
%c0 = arith.constant 0 : index
%n = tensor.dim %r, %c0 : tensor<?xf32>
```

构造 r 时已知其类型为 `tensor<?xf32>`：rank 为 1，元素为 f32，长度动态。执行时尺寸查询再产生具体值，例如 17。

于是有两个不同的答案：

| 问题 | 答案的形式 | 本例结果 |
|---|---|---|
| r 应具有哪种 Type | 编译器中的 Type 对象 | `tensor<?xf32>` |
| r 的第 0 维在运行时是多少 | 目标程序中的 SSA 值或静态常量 | `tensor.dim %input, 0` |

RankedTensorType 中的 `?` 记录动态维度；具体长度需要通过尺寸查询等 IR 产生为 SSA Value。

## 2. 结果类型从已知输入推导

本例明确要求 operands 与 result 类型相同。ODS 声明保留这一约束，并接入结果类型推导：

```tablegen
[Pure, SameOperandsAndResultType,
 DeclareOpInterfaceMethods<InferTypeOpInterface>,
 DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface>]
```

其余 operand/result 定义仍约束 ranked f32 Tensor，手写 verifier 再要求 rank=1。在固定版本中，TableGen 能利用相同类型约束生成 `inferReturnTypes`，不需要再手写一份同名实现。

因此编译器在已有两个 operands 时，可以选择不显式传入结果类型的 builder：

```cpp
my::AddOneOp::build(builder, state, input, init);
```

生成的构造代码调用类型推导，把得到的 Type 放入 OperationState 的结果类型列表。随后创建的 Operation 仍具有明确的结果类型；“推导”没有取消 IR 的类型系统。

静态与动态输入分别推导出 tensor<4xf32> 和 tensor<?xf32>。推导使用编译器已有的类型与形状信息，数值加一留给生成程序执行。

## 3. 推导与验证的分工

类型推导从已有信息得到结果类型；操作 verifier 检查实例是否满足全部约束。使用生成 builder 构造完成后，还应在适当阶段验证 IR。

输入 `tensor<4xf32>` 与 `tensor<5xf32>` 违反同类型约束，两个 `tensor<2x2xf32>` 则违反 rank=1 条件。verifier 负责检查这些输入关系，类型推导提供结果类型。

动态情况还更进一步：两个 `tensor<?xf32>` 的 Type 可以相同，运行时长度却分别为 4 与 5。静态 verifier 无法仅凭这两个 Type 发现不一致。项目应通过调用契约、已有形状证明或运行时检查保证前提；本例采用调用契约，不把类型相等写成动态长度相等。

这也是 AI 编译器中形状工作的一条边界：静态类型事实、符号关系证明和执行时条件相关，却不能互相替代。

## 4. 把结果形状具体化

消费者希望把 `%n = dim(%r,0)` 改写为 input 的尺寸，需要操作提供“怎样计算结果各维”的规则。`ReifyRankedShapedTypeOpInterface` 的实现给出这种规则。

本例只有一个结果、一维形状，所以返回的外层列表含一个结果形状，内层列表含一个尺寸项。实现的核心为：

```cpp
auto type = getInput().getType();
if (type.isDynamicDim(0))
  shapes.push_back({builder.create<tensor::DimOp>(
      getLoc(), getInput(), 0).getResult()});
else
  shapes.push_back({builder.getIndexAttr(type.getDimSize(0))});
```

静态长度 4 可以直接表示为 Attribute；动态长度需要创建 `tensor.dim`，得到目标程序中的 index Value。接口用 `OpFoldResult` 容纳这两种形式，调用者再决定何时把静态常量物化为操作。

这里物化的是计算尺寸的 IR。目标程序运行、输入长度为 17 时，这条 dim 才产生数值 17。

## 5. 通用 Pass 怎样使用形状规则

`resolve-ranked-shaped-type-result-dims` 看到 dim 的输入由某个操作产生，便尝试通过形状具体化接口取得相应结果的各维。它按结果编号与维度编号选中替代项，再替换原来的 dim。

本例的实际变化是：

```mlir
// 之前
%r = my.add_one %input outs(%init) : tensor<?xf32>
%n = tensor.dim %r, %c0 : tensor<?xf32>

// 形状规则提供的替代
%n = tensor.dim %input, %c0 : tensor<?xf32>
```

替换尺寸查询后，若 r 没有其他 use，add_one 就成为无用的纯计算，后续清理可删除它。过程依次为：构造输入尺寸查询、替换结果尺寸查询、清理死操作。

静态尺寸化为 arith.constant 4，动态尺寸保留对 input 的 dim。两条路径都从输入形状获得尺寸，无需依赖计算出的 r。

## 6. 更一般的形状关系

加一的结果形状与输入相同，是最简单的关系。切片结果的尺寸来自 sizes 参数；拼接结果某一维可能是各输入对应维的和；reshape 还需考虑元素总数和合法拆分。

处理这些情况时，先明确形状关系，再区分静态类型信息和运行时计算，最后检查越界、溢出和操作约束。生成尺寸表达式负责计算长度，约束检查负责判断该长度是否有效。

`InferShapedTypeOpInterface` 提供 shaped type components 等推导能力，适合只需要部分形状信息的消费者。Reify 则用于建立运行时尺寸计算。实现哪项接口，取决于目标 Pass 查询的内容。

## 7. 类型细化的传播边界

分析确认长度为 17 后，可以考虑将结果细化为 `tensor<17xf32>`。修改时需同步检查使用者、函数签名和区域参数，让更精确的信息与整段 IR 保持一致。

消费者可能保留动态接口，在内部利用静态事实；也可能引入允许的 `tensor.cast`；跨越自定义类型或 ABI 时还需使用[类型转换](../conversion/type_conversion)中的全边界处理。形状推导提供事实，传播策略负责维持整份 IR 的一致性。

本章工程演示两项能力：builder 推导结果 Type，以及通过 Pass 将结果 dim 替换为输入 dim 并清理无用计算。

## 检查与依据

试着预测三个变化：把 4 改成动态长度后哪些常量消失；额外读取 r 的元素后 add_one 是否还能删除；把 init 的动态长度改成与 input 不同后，静态类型检查为什么不足以保证正确。

固定实现见 [InferType 接口定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/InferTypeOpInterface.td)与 [ResolveShapedTypeResultDims 消费者](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/MemRef/Transforms/ResolveShapedTypeResultDims.cpp)。[官方形状推导概述](https://mlir.llvm.org/docs/ShapeInference/)可帮助定位设计范围；具体 API 以固定版本为准。

[19 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/19-extension-interfaces)包含动态/静态输入、生成 builder 的观察与实际尺寸改写。下一篇[区域与调用接口](./region_interfaces)把“操作提供事实，通用消费者作决定”推广到控制流。
