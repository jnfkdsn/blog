---
order: 1
updated: 2026-12-14
prev:
  text: 算子编译器
  link: /notes/compile/triton/
title: 算子编译器阅读路线
---

# 算子编译器阅读路线

这条路线以 Triton 3.8.0 为主要实现，按前置依赖学习算子编译器。网页底部的“下一篇”沿下方的编号逐篇前进，可以跨过目录边界。例如，第 2 阶段读完地址和掩码，接着讨论怎样划分算法。缓存策略留到第 5 阶段，和实际访存实现一起研究。

查某个机制时可直接用侧栏。临时打开实验、工具或扩展材料后，用浏览器返回原文，就能接着顺读。也可以按问题查[主题索引](./coverage.md)。

每篇先建立机制，再使用代码、推演或实际产物说明决定。少量实践穿插在阶段末：T1 修改真实 C++ Pattern，T2/T3 修改真实访存与归约 lowering，最后用完整项目练习定位与评估。

## 1. 编译问题与表达方式

区分作者、编译器和运行时的职责，理解块值与执行资源的关系。

1. [Triton 的块级编程模型](./design/block_programming_model.md)
2. [算子编译器的任务与编译过程](./design/compiler_tasks.md)
3. [DSL 与编程模型的设计](./design/programming_models.md)

## 2. 语言语义与算法边界

判断类型、地址和 mask 的含义，说明算法划分与搜索空间从哪里来。

1. [块值、类型与广播](./semantics/values_types.md)
2. [地址、掩码与边界访问](./semantics/addresses_masks.md)
3. [算法划分、融合与不规则工作](./design/algorithm_boundaries.md)
4. [静态编译决策与配置搜索](./tuning_runtime/static_search.md)

## 3. 前端与 TTIR

读懂表示，追踪生成过程，完成 T1 的真实 Pattern 局部修改。构建指南在动手前使用。

1. [TTIR 的块值与类型](./frontend/ttir_values.md)
2. [TTIR 的访存与可观察效果](./frontend/ttir_memory.md)
3. [TTIR 的归约、Region 与控制流](./frontend/ttir_control.md)
4. [JIT 特化与编译缓存](./frontend/specialization.md)
5. [从 Python AST 生成 TTIR](./frontend/ast_to_ir.md)
6. [规范化、组合改写与冗余消除](./frontend/canonicalization.md)
7. [构建 triton-opt 与运行单 Pass](./guides/source_build.md)
8. [观察产物、缩减输入与定位 Pass](./guides/debugging.md)

## 4. 分布式布局

手算元素的线程与局部槽，解释布局改变需要的通信。

1. [TTGIR 与分布式值](./layouts/ttgir.md)
2. [Blocked 与 Slice 布局的元素分布](./layouts/blocked_slice.md)
3. [Linear Layout 的映射与组合](./layouts/linear.md)
4. [布局转换的通信与成本](./layouts/conversions.md)
5. [用 Gluon 显式控制布局](./layouts/explicit_layouts.md)

## 5. 地址分析与访存实现

把事实传播、布局选择与目标访存连起来，完成 T2 的访存宽度规则练习。

1. [AxisInfo：从索引表达式推导地址事实](./analysis/axis_info.md)
2. [Coalesce：把地址连续性变成访存布局](./analysis/coalescing.md)
3. [布局传播、转换消除与重算](./analysis/layout_propagation.md)
4. [从分布式块值到线程局部代码](./codegen/local_values.md)
5. [全局访存的向量化与指令选择](./codegen/load_store.md)
6. [缓存策略与访问局部性](./semantics/cache_policy.md)
7. [Pass 顺序与阶段交接](./frontend/pipelines.md)

## 6. 并行归约与扫描

解释合并顺序、通信与误差，完成 Softmax 贯通和 T3。

1. [浮点归约与可重复性](./semantics/reduction_numerics.md)
2. [并行归约的分层实现](./scheduling/reduction.md)
3. [并行扫描与有序前缀](./scheduling/scan.md)
4. [原子操作、作用域与内存顺序](./semantics/memory_model.md)
5. [数学函数、Fast Math 与 FTZ](./semantics/math_functions.md)
6. [Softmax：从块表达式到并行归约](./cases/softmax.md)

## 7. 存储与矩阵实现

说明片上空间何时可复用，矩阵输入和累加器如何适配指令。

1. [存储别名、访问区域与生命周期](./analysis/alias_liveness.md)
2. [依赖、屏障与异步完成](./analysis/synchronization.md)
3. [片上空间分配与复用](./memory/allocation.md)
4. [Shared 布局、Bank 与 Swizzle](./layouts/shared.md)
5. [矩阵操作数与累加器片段](./layouts/matrix_fragments.md)
6. [矩阵计算的混合精度与缩放](./semantics/mixed_precision.md)
7. [矩阵指令选择与操作数准备](./codegen/matrix.md)

## 8. 循环与流水

画出搬运与消费的时序，贯通 GEMM 和在线 Attention，并完成可选的目标 lowering 修改。

1. [分块、循环变换与计算位置](./scheduling/loops.md)
2. [数据搬运与多缓冲协议](./memory/buffering.md)
3. [软件流水的依赖与阶段调度](./scheduling/pipeline_schedule.md)
4. [流水展开、尾部与等待](./scheduling/pipeline_expansion.md)
5. [寄存器压力、占用与溢出](./memory/registers.md)
6. [GEMM：布局、矩阵指令与流水贯通](./cases/gemm.md)
7. [Attention：在线归约、融合与存储代价](./cases/attention.md)

## 9a. 工具链与运行

追踪 LLVM、二进制、装载和启动的交接。

1. [LLVM、目标代码与二进制生成](./codegen/toolchain.md)
2. [装载、参数打包与 Kernel 启动](./tuning_runtime/runtime.md)

## 9b. 搜索与工作分配

比较候选、资源和跨块代价，进行有明确假设的测量。

1. [代价模型与性能假设](./tuning_runtime/cost_models.md)
2. [Program 调度、Persistent 与负载均衡](./scheduling/work_distribution.md)
3. [跨块结果与临时全局存储](./memory/global_scratch.md)
4. [配置搜索、计时与结果缓存](./tuning_runtime/autotuning.md)

## 10. 综合项目

从实际产物定位问题，完成实现与正反例、数值、性能评估。

1. [综合项目：布局与通信优化的完整评估](./cases/project.md)

## 11. 现代架构与后端

比较数据通路、存储与同步职责，沿具体目标分支读源码。

1. [Tensor Descriptor 与异步块搬运](./backends/descriptors.md)
2. [Hopper 与 Blackwell 的矩阵流水](./backends/hopper_blackwell.md)
3. [Warp 专职分工与生产消费协议](./scheduling/warp_specialization.md)
4. [AMD 后端：Wave、LDS 与 MFMA](./backends/amd.md)
5. [Triton-Ascend 与 NPU 编译职责](./backends/npu.md)

## 12. 稀疏与不规则计算

从大模型结构建立路由语义，再连接索引、分发、编译器访存和不规则矩阵任务。前两篇补齐 Transformer/FFN/MoE 背景；第五、六篇复用地址分析、布局与矩阵编译知识。

1. [大模型中的 Transformer 层与 FFN](./irregular/01_transformer_ffn.md)
2. [MoE 的路由、专家与条件计算](./irregular/02_moe_semantics.md)
3. [Gather、Scatter 与索引语义](./irregular/03_gather_scatter.md)
4. [MoE 的 Token 分发与结果合并](./irregular/04_dispatch_combine.md)
5. [不规则访存的分析与 Lowering](./irregular/05_indirect_lowering.md)
6. [Grouped GEMM 与专家负载调度](./irregular/06_grouped_gemm.md)
7. [稀疏表示与块稀疏计算](./irregular/07_block_sparse.md)
8. [完整 MoE 层的实现与性能归因](./irregular/08_moe_layer.md)
9. [现代 MoE：专家粒度、共享计算与路由平衡](./irregular/09_modern_moe.md)
10. [专家并行：Token 交换、负载与通信计算重叠](./irregular/10_expert_parallelism.md)
11. [设备端通信与计算融合：缓冲、信号与流水](./irregular/11_device_communication.md)

第八篇集中完成合并和 worker 分配两个局部任务，再改变一个配置并测量。第九、十篇继续讲模型演进与跨设备交接，分别用 CPU 梯度参考和实际多进程交换核验。第十一篇将有效范围、传输可见性、槽位归还与 GEMM 分片调度串起来，并用有限协议和成本模型推演。整组依赖主线的索引、矩阵与运行时知识，可以在第 9 阶段之后学习，与现代后端专题独立衔接。[实验与选定结果](../../../../examples/triton/irregular/README.md)

## 实践入口与状态

从[局部修改任务](./guides/local_changes.md)可以找到三个具体改动的文件、条件和检查命令。读到实测数字时，先从[实验说明](./guides/version_baseline.md)确认软件和设备，再看[验证记录](./guides/validation.md)中的输入范围。

例如，同一章可能用 RTX 4060 Laptop 检查数值，用另一代硬件的源码解释编译器选择。核对实际产物时，先看目标架构是否相同，再判断哪些结论可以沿用。
