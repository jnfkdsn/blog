---
order: 50
title: StableHLO、TOSA 与后端可优化表示
updated: 2026-11-24
---

# StableHLO、TOSA 与后端可优化表示

一个框架已经确定要进行张量加法、卷积或归约，但还没有决定怎样分块、如何存储以及由哪些线程执行。此时需要一种能在工具之间传递计算含义的表示；后端则还需要适合循环与数据复用分析的结构。

StableHLO 和 TOSA 都用于表达张量计算，项目可按前端和后端需要选择其中一种。本章用一项 2×3 浮点加法说明：交换表示保留了哪些计算信息，转换到 Linalg 后又获得了哪些优化所需的结构。

## 1. 高层张量加法

输入A、B均为`tensor<2x3xf32>`，结果C的每个位置为A[i,j]+B[i,j]。TOSA形式为：

```text
%r = tosa.add %a, %b
    : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
```

TOSA 在这里规定了逐元素加法及其数值要求，循环顺序、内存安排和线程映射留给后续编译阶段决定。[固定版本的 TOSA 设计](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Dialects/TOSA.md)介绍了它的表达范围和数值目标。

## 2. 转换为访问关系与标量区域

固定工程对函数运行tosa-to-linalg，实际得到tensor.empty和linalg.generic：

```text
indexing_maps = [(i,j)->(i,j), (i,j)->(i,j), (i,j)->(i,j)]
iterator_types = ["parallel", "parallel"]
```

区域读取两个输入元素，生成arith.addf，并yield结果。这里的empty只提供目的张量，输出初值没有被读取。

计算仍然是同一项加法，但映射和迭代类型现在成为显式结构，后续可以应用已经学习的tiling、fusion、bufferization与vectorization。转换没有自动选择最终设备调度，也没有让输出从tensor必然变成memref。

这个同形状浮点加法可以使用下面的短 pipeline。涉及广播、量化或其他操作时，还需要相应的转换规则来保持它们的语义。

## 3. StableHLO 的项目边界

StableHLO 由 OpenXLA 维护，用于在框架与编译器之间传递机器学习计算，并提供操作语义、发布与序列化兼容策略。[项目说明](https://openxla.org/stablehlo)介绍了这些约定。

对应加法可在StableHLO中表达为张量级add，但本工作区的固定LLVM工具没有因此自动具备StableHLO注册和转换。该项目位于独立仓库，需要使用匹配的项目工具链；本篇没有把generic unknown-op解析当成真实StableHLO验证。

项目可以从框架进入 StableHLO，也可以直接进入 Linalg 或其他 IR，再接入适合自己的后端。[Torch-MLIR 源码篇](../../tutorials/pipelines/frontend)展示了一条具体的前端转换路径。

## 4. 选择共同边界时要核对什么

接入一个新项目，先明确双方支持的操作、类型、动态形状和数值契约，再确认版本及序列化范围。然后用一个有限模型观察它经过哪些实际阶段，哪些操作仍未合法化。

交换表示保留计算含义，Linalg 等结构化表示暴露循环和数据访问，GPU/HIVM 等目标相关表示继续表达执行和资源约束。编译器根据下一阶段需要的信息，选择并连接这些表示。

本篇TOSA加法已完成解析与真实Linalg转换；StableHLO部分是项目定位与官方规范入口，没有构建或执行该项目。若后续研究任务需要它，应固定该项目与LLVM依赖，再选一项操作完成定义、转换、边界及执行验证。

## 依据与实践

TOSA转换入口：[TosaToLinalg](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp)。StableHLO的操作行为以[官方规范](https://openxla.org/stablehlo/spec)及对应版本为准。

[25 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/25-domain-extensions)保留本篇完整TOSA输入和Linalg输出。有限练习：解释输出generic的三个identity map分别属于哪个operand，再连接已学的CPU贯通链。
