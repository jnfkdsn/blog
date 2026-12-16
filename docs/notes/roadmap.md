---
order: 1
title: 按问题选读
updated: 2026-12-14
---

# 按问题选读

<span id="学习路线"></span>

一个模型可以从不同地方读起。看数学表达式，关心的是结果依赖哪些输入。打开一个编译产物，关心的是谁在执行计算。拿到一次推理请求，还要知道它什么时候能用上设备、哪些状态留给了下一次调用。

下面按手头的问题跨专题阅读。想从构造编译器或运行模型开始，可以先看[教材的两条学习路线](../book/index.md)。

## 从手里的问题进入

| 想看清的事情 | 适合从这里开始 |
|---|---|
| 模板、对象和所有权怎样组成一个可扩展的编译器 | [C++ 工程基础](./cpp/index.md)与 [MLIR](./compile/mlir/index.md) |
| 矩阵的一个元素何时能交给下一步 | [矩阵乘法的归约初始化与更新](./compile/tvm/04_tensor_ir.md#_4-归约初始化与更新)和[不同机器上的同一个矩阵块](./hardware/npu/block_delivery.md) |
| 线程为什么要等待，计算单元为何有时吃不满数据 | [GPU 架构](./hardware/gpu/index.md)或 [NPU 设计](./hardware/npu/index.md) |
| 怎样亲手写出一份并行实现，检查它改变了哪些读写 | [CUDA](./kernels/cuda/index.md)、[Ascend C](./kernels/ascend-c/index.md)与[算子编译](./compile/triton/index.md) |
| 推理请求如何触发计算，哪些数据需要保留 | [因果前缀与 KV 缓存](../book/courses/language-models/generation/cache.md)与 [nano-vLLM](./inference/nanovllm.md) |

## 沿一次注意力计算走一遍

先[算出一行注意力权重](../book/courses/language-models/transformer/scores.md)，记下这次查询能看到哪些位置。再看 [FlashAttention](./kernels/algorithms/flash_attention.md) 怎样逐块取得新的分数，旧结果为什么要重新缩放。

接着选一个实现读。[在线更新的 MLIR 实现](./compile/mlir/tutorials/kernels/online_attention.md)适合看哪些状态要从一轮带到下一轮。[硬件上的数据交接](./hardware/npu/block_delivery.md)适合看这些量由谁持有、什么时候可以覆盖。回到推理系统，区分一次计算内部需要保留的统计量，和下一次生成仍要使用的 KV 缓存。

顺着其中一处判断，可以再去读[论文](./papers/index.md)或做[一个可以检验的改动](./compile/capabilities.md)。例如把整行改成几个块，先写下自己认为需要保留的状态，再用最大值出现在最后一块的输入检验。
