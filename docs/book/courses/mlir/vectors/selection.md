---
title: 收缩降低的模式选择与逐维回退
description: 沿固定版源码定位专用模式的拒绝和通用路径的接手，解释相同的点积形态。
keywords: lower_contraction、VectorContractLowering、Dot、OuterProduct、matmulintrinsics、模式匹配
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 收缩降低的模式选择与逐维回退

把[同一份收缩](../../../../../examples/mlir/tensor-compiler/vectors/results/contract.mlir)分别交给[外积调度](../../../../../examples/mlir/tensor-compiler/vectors/schedules/outerproduct.mlir)和[点积调度](../../../../../examples/mlir/tensor-compiler/vectors/schedules/dot.mlir)。第一份结果有 `vector.outerproduct`，第二份结果有一维向量乘法和水平归约。看起来两条专用改写都成功了。

在 MLIR 20.1.8 的[点积模式入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L665-L677)，有两行足以改变这个判断。

```cpp
if (maskOp)
  return failure();
```

本例在收缩外还包着 `vector.mask`。即使有一次执行恰好落在完整块里，这个模式匹配时看到的仍然是一条带掩码的操作。它会在检查用户选了哪一种策略之前退出。

## 一次模式失败后，谁继续处理收缩

回到[发起这些尝试的改写](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L923-L1026)。它先给若干专用实现机会，各实现还有自己的策略开关与形状要求。若某个尝试交回一个新值，就可以用它替换原来的计算。若这些尝试都不适用，后面还有一段按维度拆分的算法。

例如选择 `outerproduct`，对于本例的标准矩阵映射，[外积模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L642-L663)能同时重排数据和掩码。把策略换成 `dot`，外积模式不再适用，专用点积模式又拒绝掩码。此时整条改写还没有失败。回退算法只需要识别各维的角色。

## 从三维迭代空间剥到一维

先找批次维。这样的维度同时出现在两个因子里，又保留在输出中。固定一个批次坐标，就得到规模更小的收缩。这里 A 用 $(u,t)$，B 用 $(t,v)$，共同使用的 t 被归约掉了，所以没有批次维。

接着从左因子寻找没有参与归约的自由维 u。依次固定 $u=0,1$，每次取 A 的一行、保留整个 B，取对应的一行部分和与一片 3×4 的掩码。原先的矩阵乘法就分成两次行向量乘矩阵。

再固定右因子的自由维 v。此时 B 只需要一列，初值只剩一个数，掩码也只剩沿 t 的四位。两个因子的类型都变成 `vector<4xi32>`，正好进入[递归终点](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L1149-L1159)。

## 如何核对生成的点积

在[生成结果](../../../../../examples/mlir/tensor-compiler/vectors/results/dot.mlir)中找第一个输出。`%18` 是 A 的第一行，`%26` 由 B 第一列的四个数拼成。`%27` 和 `%28` 分别取出该输出的旧值和掩码。

```mlir
%29 = arith.muli %18, %26 : vector<4xi32>
%30 = vector.mask %28 {
  vector.reduction <add>, %29, %27 : vector<4xi32> into i32
} : vector<4xi1> -> i32
```

每个函数有 $2\times3$ 次这样的归约。[翻译后的 LLVM IR](../../../../../examples/mlir/tensor-compiler/vectors/results/dot.ll) 中可以找到 `llvm.vp.reduce.add.v4i32`。它依次接收初值、乘积、掩码和显式向量长度 4。最后一个参数允许考察四个位置，是否计入各项还要看掩码。

## 从初值加入的位置区分专用点积和通用拆分 {#一个可以分辨两条路径的细节}

再用同一条调度处理[不带掩码的完整块](../../../../../examples/mlir/tensor-compiler/vectors/inputs/full.mlir)。这次[专用点积模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L760-L783)能够匹配。[结果](../../../../../examples/mlir/tensor-compiler/vectors/results/full.mlir)仍有六次归约，但每次只合并乘积。六项拼成矩阵后，最后一条 `arith.addi` 才把旧部分和整块加回来。对照上面 `%30` 的最后一个操作数，差别就在**初值什么时候进入加法**。对这里的整数相加，两种写法等价。

这解释了两种不同的证据。模式的条件和调用次序说明**为什么走到了这里**。最终的形状和操作说明**现在要做什么**。只看第二种证据，无法分辨专用模式和通用拆分。
