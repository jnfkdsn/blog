---
title: 步长为 2 的合法切片为何未能融合
description: 隔离一次 Tensor 辅助函数调用，定位步长检查与结果映射检查各自所在的位置。
keywords: replaceExtractSliceWithTiledProducer、切片步长、融合失败、tensor.extract_slice、TilingInterface
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 步长为 2 的合法切片为何未能融合

一张 $3\times5$ 的矩阵乘法结果上有两位使用者。两者都从第 2 行第 1 列起，各取两项。第二位使用者把**源列步长**改为 2。下面是[两个操作](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/slice.mlir)的索引部分。

```mlir
%adjacent = tensor.extract_slice %p[2,1] [1,2] [1,1] ...
%strided  = tensor.extract_slice %p[2,1] [1,2] [1,2] ...
```

两份结果的类型都是 `tensor<1x2xi32>`。第一份要列 1、2，第二份要列 1、3。若生产者只能听到偏移 `[2,1]` 和大小 `[1,2]`，两次请求就一模一样。

## 把整条调度缩小到一次调用

[对照程序](../../../../../examples/mlir/tensor-compiler/scheduling/slice.cpp)先收集两个切片，避免一边遍历一边插入的新切片也被算进去。然后在每个切片之前建立构造器，把切片和它所读的生产者结果交给同一个辅助函数。

```cpp
auto result = tensor::replaceExtractSliceWithTiledProducer(
    b, slice, producer);
```

[本次记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/local.txt)的第一项成功，第二项被拒。看[辅助函数的主体](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Tensor/Transforms/SwapExtractSliceWithProducerPatterns.cpp#L22-L42)，它依次做三件事。

1. 检查生产者能否回答 `TilingInterface` 查询。这里两处接到同一个矩阵乘法，均能通过。
2. 逐轴检查切片步长能否被判定为常数 1。第二个切片到这里就退出了。运行时恰好为 1、编译时却无法证明的步长也不能靠这个检查放行。
3. 传递结果编号、偏移和大小，请生产者生成局部值。传参里没有步长。第一处此时才进入上文的结果映射检查。

所以这次第二处失败并没有问到矩阵乘法的输出映射。换一份更强的逆像求解算法放进 Linalg 模型，并不能改变这一处结果。

## 成功以后为什么还有原乘法

[输出](../../../../../examples/mlir/tensor-compiler/scheduling/results/slices.mlir)里有两个 `linalg.matmul`。新的一项用 A 的第 2 行和 B 的第 1、2 列做乘法，交给第一个返回位置。第二个返回位置仍从完整乘法的结果跨步取数。辅助函数返回的是新建操作与值，实验调用者负责替换成功的切片并删除它。没有任何一步授权它删除仍在被使用的整张结果。

这是一份能检查接口行为的程序，却很可能不是想要的执行方案。若本来就得算出整张 P，再算这两个位置会多做八次乘法。另一种可能的构造是对 B 和初值精确取列 1、3，在局部用紧凑的列编号执行乘法。它还要处理切片布局，并评估两个使用者之间的重复工作。一次辅助函数的拒绝没有回答这些问题。
