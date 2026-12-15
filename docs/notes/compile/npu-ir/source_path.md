---
order: 110
title: 沿 HIVM 向量加法追踪定义与消费
updated: 2026-12-15
prev: false
next: false
---

# 沿 HIVM 向量加法追踪定义与消费

学习过 MLIR 的定义、Pass 和 Conversion 后，可以用一个真实操作检查这些机制怎样合作。这里选择 AscendNPU-IR 的 `hivm.hir.vadd`，沿声明、接口、改写、下游调用和集成测试追一条有限路径。

[NPU 表示与执行约束](/notes/compile/mlir/compiler/targets/npu_constraints)介绍了 GM→UB→向量加法→GM。本篇沿源码继续追踪块级操作的定义、接口及实现选择。

## 1. 块级加法保留的契约

集成例子把两份 16 元素 i16 输入搬入 UB，然后计算：

```text
hivm.hir.vadd ins(%a_ub, %b_ub :
  memref<16xi16, #hivm.address_space<ub>>,
  memref<16xi16, #hivm.address_space<ub>>)
  outs(%c_ub : memref<16xi16, #hivm.address_space<ub>>)
```

这条操作同时留下计算种类、输入输出、元素类型和存储位置。即使最后会变成库调用或低层指令，前面的内存与同步分析仍可利用这些信息。

`HIVMVectorOps.td` 中的 `VAddOp` 继承二元 elementwise 基类，并附加元素类型、向量化、计算单元和接口等约束。读者不必一次展开所有 Trait：当前要检查的是两个源值怎样对应加法输入、dst 怎样表达写入位置、哪些 dtype/形式被该路径支持。

## 2. ODS 生成与手写实现的接合

构建配置把 `HIVMVectorOps.td` 交给 `mlir_tablegen`，分别生成 `HIVMVectorOps.h.inc` 与 `HIVMVectorOps.cpp.inc`。前者被公开头文件接入，后者在操作实现与 Dialect 注册所需位置按生成宏接入。

这与教学 `my.add` 是同一种工程机制，但生成接口只解决结构与入口，不会自动写出向量加法的所有目标实现。后续的向量化、额外 buffer、库函数约定和标量展开仍由对应手写实现或共享模板提供。

实际阅读时可以先把生成步骤理解为“使 VAddOp 的类型、字段和声明可供 C++ 使用”。等到某个访问器或验证行为影响当前结果，再查它对应的生成代码。本次只核对生成配置和 include 接合，未构建该 fork 的 `.inc`，因此不展示伪造的生成输出。

## 3. 接口如何影响实现选择

库调用路径需要回答：当前操作支持的最大 rank 是多少？库函数叫什么？需要哪些额外缓冲区或参数？这些问题由 `OpWithLibraryFunction`、`ExtraBufferOpInterface` 等协议提供信息。

例如，固定版本给 VAddOp 的库路径记录了最大 rank=3。当一个 buffer 操作高于这个 rank，转换不能原封不动把所有维度交给三维库例程；需要把外层维度展开为循环，再将局部子视图交给可接受的实现。

接口将 rank 判断和参数组织提供给通用消费者。各操作负责返回准确的 rank、额外 buffer 大小和调用参数，使后续构造的低层调用满足契约。

## 4. 向量操作到库调用的规则

在 memory-based 的 `HIVMToStandard.cpp` 中，`VectorOpToLibraryCallPattern<VAddOp>` 是 VAdd 的消费者之一。核心处理为：

```text
确认当前是 buffer 语义
    ↓
从操作接口取得库函数名、最大 rank 和调用参数
    ↓
rank 足够低：直接生成调用
rank 过高：构造外层循环与低秩子视图，再生成调用
    ↓
替换/删除原来的 HIVM 操作
```

`hasPureBufferSemantics()` 检查这条路径的前提：输入已经完成相应 Tensor 到存储表示的转换。

Pass 将 VAdd 等操作设为非法，注册规则后执行 Conversion。这里的 Standard 路径将其改写为 func、MemRef、Arith、SCF 等共同组成的低层表示。

## 5. 用上游测试检查具体边界

`libcall-noinline-membase.mlir` 明确指定 Ascend910B1，输入是一维 16 元素 f16 向量加法。FileCheck 期待产生 `vadd_1d_half` 的私有声明，并分别检查内联策略；结合前面的规则，可追踪调用怎样引用这个声明。

```text
Ascend910B1 一维 f16 的 hivm.hir.vadd
          ↓ 该测试配置的转换
func.call @vadd_1d_half(...)
```

下面展示固定上游测试要求的调用形态。实际名称和参数由类型、rank、广播及目标配置决定，可结合各项输入逐一追踪。

查看测试时，先对照输入、RUN 和 CHECK，确认触发的实现分支。Pass 入口还会按架构选择 memory-based 或 RegBase/SIMT 等路径。

## 6. 从库调用继续到设备产物

HIVM 在内存规划、必要展开和同步处理后进入低层转换。生成库调用后，还要链接实现、处理 ABI 和剩余操作，再生成目标代码。

这里应给阅读链设置一个可解释的边界：本篇追清 VAdd 的结构、实现接口和一种明确消费者，再用集成测试连接运行时。若任务变成优化特定 dtype 的例程或生成新目标指令，再沿所选库函数实现继续深入，不必从一开始遍历全部库和后端。

## 7. VecAdd 集成测试的运行时闭环

上游集成输入直接从 HIVM 开始，经 `bishengir-compile` 生成 kernel.o。C++ 驱动读取产物，注册设备 binary 和名为 add 的函数，分配输入输出并复制数据，最后启动并等待。

关键次序是：

```text
读取 kernel.o → 注册 binary / function
    → 分配设备缓冲区 → 输入复制
    → rtKernelLaunch → stream synchronize
    → 输出复制 → 比较期望值 → 释放资源
```

输入为 0—15 与十六个 1，期望输出 1—16。调用者按此样例的 ABI 准备三个设备指针；不要拿标准 MLIR CPU 实验的完整 MemRef descriptor 直接替换它。类型降低与 Host 参数打包必须属于同一约定。

这条路径把 ODS、分析与转换连接起来：定义块级语义，查询操作信息，选择目标实现，再由运行时将输入交给设备。

## 8. 固定版本与阅读产物

本篇核对提交 `37c6ebc33d1789500014e6a7b2b62164b3cb566b`，LLVM gitlink 为 `06913395ef8aca66a9814723f4ccc616570b0fed`。当前没有构建该 fork、调用 CANN 或执行 NPU；上述期望来自上游源码与测试，不计入本机设备数值证据。

对应源码位置：

- [操作定义与生成配置](https://github.com/Ascend/AscendNPU-IR/tree/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/include/bishengir/Dialect/HIVM/IR)：跟 VAddOp 和 HIVMVectorOps 的 TableGen 目标。
- [库接口实现](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp)：确认消费者查询的信息。
- [HIVMToStandard](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/HIVMToStandard/HIVMToStandard.cpp)：跟模板规则、目标合法性和架构分支。
- [转换测试](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/HIVMToStandard/HIVMToStandard/libcall-noinline-membase.mlir)与[VecAdd 集成工程](https://github.com/Ascend/AscendNPU-IR/tree/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Integration/HIVM/VecAdd)：分别观察局部输出契约与完整调用链。

可以把阅读结果写成三条可核对的结论：当前输入走哪条 rank/dtype 分支；哪个接口答案决定调用；哪项前置未满足会使这条路径不成立。后续为 NPU 增加操作或改写时，就能据此列出需要同时维护的定义、消费者和测试。


[回到昇腾源码与案例](./index.md)
