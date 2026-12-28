---
title: 函数边界上的借用与所有权转移
description: 用一个原样返回参数的函数说明，最后一次读取和负责释放是两个不同的问题。
keywords: ownership、buffer-deallocation-pipeline、所有权、借用、返回别名、clone
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 函数边界上的借用与所有权转移

## 最后一个读者需要知道什么

```mlir
func.func @identity(%x: memref<4xi32>) -> memref<4xi32> {
  return %x : memref<4xi32>
}
```

调用者有一个四元素数组 X，调用 `identity(X)` 得到 Y。它打算分别用完 X 和 Y 就释放。照字面执行这三行，若先释放 X，再读 Y，读到的地址已经失效。若最后才释放两者，仍会重复释放。

上一章的 `@step` 在返回前还做了一遍加一。去掉计算，困难原封不动。哪怕精确知道两次最后使用的位置，仅凭这些位置也决定不了要释放几次。**释放针对整次分配，负责释放的一方必须明确。** 这份责任叫所有权。它可以跨函数转移。

## 一套可以分别编译的约定

本章采用 MLIR 20.1.8 [默认释放管线的函数约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/OwnershipBasedBufferDeallocation.md#L58-L77)。

- 参数借给被调方。传参本身不转交释放责任。被调方能否写入由另外的约定决定。
- 返回 MemRef 时将释放责任交给调用者。在这个接口下，调用者可以把取得的对象继续返回给它的上层。
- 返回的分配不能同时是任一个输入的分配。即便输入只用数组前四格，返回的是后四格，归还前四格所在的分配也会使后四格失效。

这样，处理调用的一方无须分析每条返回路径。代价就在 `identity` 里。看[插入所有权信息后的 IR](../../../../../examples/mlir/tensor-compiler/buffers/results/responsibility.mlir)，选择条件是常量 `false`，实际进入 `bufferization.clone` 那一支。经过[简化和降低](../../../../../examples/mlir/tensor-compiler/buffers/results/release.mlir)，函数只剩分配、复制、返回三步。这里执行的确实是复制。返回以后 X 和 Y 各自有一份存储。

这要求接口允许交付内容相同的独立结果。若原本提供的是可写的切片 API，用户写 Y 就是为了更新 X，复制已经改变了程序行为。这样的接口可以由调用者保有整块分配，仅在内部传递视图，或另行定义借用结果的边界。不能对任意带有别名承诺的程序直接套用上面的约定。对外部函数，管线也只能相信实现遵守约定。

## 在哪一步引入释放

第 39 章交付的是已有 `alloc`、还没有给临时对象安排释放的程序。这里保留结构化分支和循环，先运行 [`buffer-deallocation-pipeline`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Pipelines/BufferizationPipelines.cpp#L21-L36)，再用 `convert-bufferization-to-memref` 处理留下的克隆等操作。分支出口、循环携带量可以直接表达对象从哪里来，又交给谁。过早把循环改成显式的控制流回边，会超出这版所有权分析支持的范围。

下面分别看两次变换。第一次把谁拥有缓冲写成 SSA 值。第二次利用已知的别名和控制条件，把能确定的部分化成普通的条件与释放操作。
