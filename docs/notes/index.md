---
order: 0
title: 专题知识库
---

# 专题知识库

这里按主题查找源码、硬件指令、实验与案例。想跟着同一个问题跨领域阅读，可以[按问题选读](./roadmap.md)。要从头学习一门课，请打开[课程目录](../book/courses/index.md)。

## 领域导航

| 领域 | 主要内容 | 阅读入口 |
|---|---|---|
| 编程基础 | C++ 对象、所有权、模板、构建与并发 | [C++ 工程基础](./cpp/) |
| 编译器 | IR、分析与变换、图编译、算子编译、代码生成与运行时边界 | [编译器](./compile/) |
| 硬件架构 | GPU 的线程与矩阵流水，NPU 的阵列、缓冲和核间数据通路 | [AI 加速器硬件架构](./hardware/) |
| 算子编程与优化 | CUDA、Ascend C、计算与访存、算子算法和性能分析 | [算子编程与优化](./kernels/) |
| 模型与推理系统 | 模型计算、KV cache、量化、请求执行与推理引擎 | [模型与推理系统](./inference/) |

## 独立选读

- [张量计算](./compile/ai-basics/index.md)　坐标、归约、中间值、存储和跨设备计算。
- [循环优化](./compile/traditional/loop_optimization.md)　从访存依赖判断交换、外提和向量化何时成立。
- [昇腾源码与优化案例](./compile/npu-ir/index.md)　沿一条操作找实现，或从一次多余搬运追到形成它的判断。
- [系统对照](./compile/compiler_courses_coverage.md) · [MLIR 机制](./compile/mlir/coverage.md) · [Inductor 优化](./compile/pytorch-compiler/inductor/coverage.md) · [Triton 主题](./compile/triton/coverage.md)

## 常用系列

- [MLIR](./compile/mlir/)：核心 IR、方言语义、编译机制与贯通案例。
- [TVM](./compile/tvm/)与 [PyTorch Compiler](./compile/pytorch-compiler/)：从同一个小模型观察两套独立的编译系统。
- [Triton 与 Triton-Ascend](./compile/triton/)：块级编程模型与目标编译路径。
- [CUDA](./kernels/cuda/)与 [Ascend C](./kernels/ascend-c/)：两类硬件上的算子表达、数据搬运与执行。
- [模型执行基础](./inference/model_architecture)、[量化](./inference/quantization/)与 [nano-vLLM](./inference/nanovllm)：从模型计算走向推理系统。

## 论文阅读

[论文阅读](./papers/index.md)按主题汇集各方向的单篇笔记，可以从研究问题找到相关工作及其关键实验。

## 实践与项目

[工程实践](../posts/index.md)收录完整实现与测量记录，[项目实战](../projects/index.md)列出可以复查的实验和源码。需要与旧文比较时，可查 [Inductor 旧版资料](./compile/pytorch-compiler/inductor/archive/index.md)。
