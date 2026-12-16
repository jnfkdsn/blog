---
order: 20
title: 编译器
updated: 2026-12-15
prev: false
next:
  text: AI 编译器技术全景
  link: /notes/compile/stack
---

# 编译器

[按课学习](../../book/compiler/index.md) · [全书目录](../../book/compiler/curriculum.md) · [专题知识库](../index.md)

AI 编译器接收一段描述模型或算子的程序，为它选择实现，并把这些实现组织成能在目标机器上运行的程序。研究编译器，可以从程序本身的含义开始，也可以从一份生成代码返回去，找出编译器在哪一步作了关键决定。

**第一次接触 AI 编译，可以先读[技术全景的开头](./stack.md#从模型到一次执行)，再读 [TVM 首页](./tvm/index.md)和[第一章](./tvm/01_execution.md)。** 全景里先认清一段模型、执行计算的函数和调用它们的程序。到了 TVM，跟着一个输出走一遍，看看编译器准备了什么，一次运行又填进了什么。

<span id="读完-tvm-以后"></span>

## 从 TVM 第一章出发

一次构建产生三次数值调用，另一次只调用一个计算函数，两份程序却交出了相同结果。接着读[编译器究竟能改变什么](../../book/courses/compilation-principles/contract.md)。当调用者还要取出中间的一张表，原来的实现还合用吗？[计算图中的值与使用](../../book/courses/compilation-principles/values.md)再把视线放到程序内部，看加法用了两次同一个值，编译器需要做几次计算。

想自己构造编译器，从[传统编译原理的前端与控制流](../../book/courses/traditional-compiler/index.md#从源码读到-ssa)开始。能沿分支和循环回边说出每次传来哪个值，就可以进入 [MLIR 的前八章](../../book/courses/mlir/representation/representations.md)。研究移动一段计算的条件时，再回到[循环不变量外提](../../book/courses/traditional-compiler/optimization/licm.md)。

还可以沿第一次调用中的某个细节继续读。

- 想完整看懂 TVM，从[第二章](./tvm/02_relax.md)继续，沿[八章目录](./tvm/index.md#八章里用到的程序)一直到修改和验证程序。
- 同一段 Python 函数换一批输入，编译器还会用上次的程序吗？从[捕获](./pytorch-compiler/02_capture.md)读到[特化](./pytorch-compiler/03_specialization.md)。
- 三步合成一个函数，中间数组还在吗？对读[第三章的分组](./tvm/03_graph_optimization.md#_5-relax-分组与-tensorir-函数组合)、[第五章的内联](./tvm/05_schedule.md#_5-回到原模型-能否直接去掉加法矩阵)与[第七章的实际写入](./tvm/07_runtime.md#_2-2-回到小模型-追两张临时矩阵)。
- 循环切成小块以后，哪些线程读哪些数？先看 [GPU 怎样执行程序](../hardware/gpu/index.md)，再进 [Triton 的布局](./triton/layouts/index.md)。想完整学习算子编译，可以从 [Triton 课程首页](./triton/chapter_plan.md)开始。

下面按研究内容列出已有课程和专题。

## AI 编译与计算数学

[TVM 全链路编译](./tvm/index.md)从一次调用回到 Relax 函数与图变换，再进入 TensorIR 的[计算块](./tvm/04_tensor_ir.md)和[调度](./tvm/05_schedule.md)，最后讨论实现选择与运行时。

**AI 编译通用原理**从[程序要交付的结果](../../book/courses/compilation-principles/contract.md)讲到[谁在使用一个值](../../book/courses/compilation-principles/values.md)。需要核对两套实际系统各自的选择，可以对读[同一层交给 TVM 和 PyTorch](./compiler_comparison.md#三种返回方式对照)。

把一次使用细化到元素，试着从[迭代坐标](./mlir/dialects/linalg/iteration_maps.md)推出对应的输入下标。要判断两个下标会不会读到同一处，还要看[视图与存储](../../book/courses/traditional-compiler/storage/views.md)。若改变数字的表示，[量化](../inference/quantization/index.md)会进一步讨论误差、参数和执行方式。

## 语言与编译理论

[程序语义与求值](../../book/courses/programming-languages/evaluation.md)从求一个表达式的值，逐步讲到函数究竟能看见哪一次声明、读到哪一次写入。想追究一个看似简单的等式究竟在哪些条件下成立，可以对读[整数加零消除](./mlir/compiler/transforms/index.md)与[浮点求和的次序](../../book/courses/traditional-compiler/optimization/vectorization.md#向量归约为什么可能改变结果)。

[传统编译原理](../../book/courses/traditional-compiler/index.md)从[词法与自动机](../../book/courses/traditional-compiler/frontend/tokens.md)、[两类语法分析](../../book/courses/traditional-compiler/frontend/prediction.md)和名字解析讲到[控制流](../../book/courses/traditional-compiler/control-flow/expressions.md)、[从树构造基本块](../../book/courses/traditional-compiler/control-flow/from-tree.md)和[沿路径读懂 SSA](../../book/courses/traditional-compiler/control-flow/ssa.md)。读到优化部分，可以从[数组下标推导循环依赖](../../book/courses/traditional-compiler/optimization/dependences.md)，再看[生成的向量循环](../../book/courses/traditional-compiler/optimization/vectorization.md)。

## 编译器构造与目标后端

**[MLIR 与多层中间表示](../../book/courses/mlir/index.md)** 可以从一个函数开始，逐步学习怎样定义一门语言、构造分析与重写，再研究结构化计算如何变成可执行程序。前八章按正式课顺序阅读，其他机制可以从[专题补读目录](./mlir/chapter_plan.md)按需查找。查机制可直接进入[方言定义](./mlir/compiler/ir_definition/index.md)、[分析](./mlir/compiler/analysis/index.md)、[转换](./mlir/compiler/conversion/index.md)、[缓冲化](./mlir/compiler/memory/index.md)或[结构化优化](./mlir/compiler/optimization/index.md)。

目标决定哪些实现可以落地。可以沿 [LLVM 与 CPU 调用](./mlir/tutorials/pipelines/cpu.md)、[GPU 代码生成](./triton/codegen/index.md)或 [AscendNPU-IR 源码与案例](./npu-ir/index.md)分别读。昇腾的 [Store 与 InsertSlice](./npu-ir/insert_slice_transfer.md)展示一项逻辑更新如何引出冗余搬运。

## 模型编译与训练

[PyTorch Compiler](./pytorch-compiler/index.md)从 Python 捕获、断图和特化讲到部署与[训练](./pytorch-compiler/08_training.md)。[Inductor](./pytorch-compiler/inductor/index.md)进一步进入联合图、内部表示、调度、代码生成和内存复用。[系统对照](./compiler_comparison.md)让 TVM 与 PyTorch 编译同一段计算，比较两者怎样处理输入、表示与交付。

## 算子算法与编译

[算子编程](../kernels/index.md)从算法出发，给出 CUDA 与 Ascend C 的显式实现。[Triton 算子编译器](./triton/index.md)研究编译器如何从块程序推导线程分工、地址、数据交换和指令。可以[顺读整课](./triton/chapter_plan.md)，也可以从[布局](./triton/layouts/index.md)、[分析](./triton/analysis/index.md)、[存储](./triton/memory/index.md)、[流水](./triton/scheduling/index.md)或[稀疏与不规则计算](./triton/irregular/index.md)进入。

## 并行计算与体系结构

[GPU](../hardware/gpu/index.md) 与 [NPU](../hardware/npu/index.md) 都可以独立学习。研究 GPU 的一项机制，可读 [SM 微体系结构](../hardware/gpu/microarch/index.md)、[Tensor Core](../hardware/gpu/tensor_core/index.md)、[异步流水](../hardware/gpu/async_pipeline/index.md)与[整卡调度](../hardware/gpu/device_scheduling/index.md)。研究具体处理器，可读 [Blackwell SM100](../hardware/gpu/blackwell.md)、[AMD CDNA](../hardware/gpu/cdna.md)、[TPU](../hardware/npu/tpu.md)或[昇腾](../hardware/npu/ascend.md)。

## 执行系统与分布式编译

从[一次运行时调用](./tvm/07_runtime.md)到[存储与复用](./pytorch-compiler/inductor/07_memory_runtime.md)，可以追踪谁在何时使用结果。跨设备时，[专家并行](./triton/irregular/10_expert_parallelism.md)与[设备通信](./triton/irregular/11_device_communication.md)继续讨论工作怎样分发。请求和跨次调用的状态见[模型与推理系统](../inference/index.md)。

## 自动优化与软硬件协同

从 [Roofline](../kernels/cuda/roofline.md)理解计算与带宽的限制，读[代价模型](./triton/tuning_runtime/cost_models.md)和[自动调优](./triton/tuning_runtime/autotuning.md)比较预测与实测。换一台机器，可以从[同一个矩阵块](../hardware/npu/block_delivery.md)重新判断数据应该在哪里复用。

[独立项目](./capabilities.md)和[论文阅读](../papers/index.md)可以从任意方向进入。查找具体实现还可以用 [TVM 与 PyTorch 主题对照](./compiler_courses_coverage.md)、[MLIR 索引](./mlir/coverage.md)和 [Triton 索引](./triton/coverage.md)。
