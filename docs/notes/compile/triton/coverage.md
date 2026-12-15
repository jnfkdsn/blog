---
order: 99
prev: false
next: false
excludeFromSidebar: true
title: Triton 主题索引
updated: 2026-12-15
---

# Triton 主题索引

从一次矩阵乘法里看到多出来的搬运，可以先查 D 的布局，核对同一组数在转换前后由哪些线程持有。再到 G 查经过了哪块存储，最后用 I 的方法在目标代码里找对应的指令。初次系统学习可走[顺读目录](./chapter_plan.md)。

## A　编程模型与编译边界

| 查找的概念 | 相关正文 |
|---|---|
| A1 算子编译器的职责 | [算子编译器的任务与编译过程](./design/compiler_tasks.md) |
| A2 编程模型设计 | [DSL 与编程模型的设计](./design/programming_models.md) · [Triton 的块级编程模型](./design/block_programming_model.md) |
| A3 算法与 kernel 边界 | [算法划分、融合与不规则工作](./design/algorithm_boundaries.md) |
| A4 抽象约束与不规则工作 | [算法划分、融合与不规则工作](./design/algorithm_boundaries.md) · [不规则专题](./irregular/index.md) |
| A5 编译全链路总览 | [算子编译器的任务与编译过程](./design/compiler_tasks.md) |

## B　语言、数值与内存语义

| 查找的概念 | 相关正文 |
|---|---|
| B1 块值、类型与广播 | [块值、类型与广播](./semantics/values_types.md) |
| B2 地址、掩码与边界 | [地址、掩码与边界访问](./semantics/addresses_masks.md) |
| B3 浮点归约与可重复性 | [浮点归约与可重复性](./semantics/reduction_numerics.md) |
| B4 混合精度矩阵计算 | [矩阵计算的混合精度与缩放](./semantics/mixed_precision.md) |
| B5 数学函数与编译选项 | [数学函数、Fast Math 与 FTZ](./semantics/math_functions.md) |
| B6 原子操作与内存模型 | [原子操作、作用域与内存顺序](./semantics/memory_model.md) |
| B7 缓存与访存策略 | [缓存策略与访问局部性](./semantics/cache_policy.md) |

## C　特化、前端与中间表示

| 查找的概念 | 相关正文 |
|---|---|
| C1 JIT 特化与缓存 | [JIT 特化与编译缓存](./frontend/specialization.md) |
| C2 前端生成 | [从 Python AST 生成 TTIR](./frontend/ast_to_ir.md) |
| C3 TTIR 设计 | [TTIR 的块值与类型](./frontend/ttir_values.md) · [TTIR 的访存与可观察效果](./frontend/ttir_memory.md) · [TTIR 的归约、Region 与控制流](./frontend/ttir_control.md) |
| C4 规范化与冗余消除 | [规范化、组合改写与冗余消除](./frontend/canonicalization.md) |
| C5 Pipeline 组织 | [Pass 顺序与阶段交接](./frontend/pipelines.md) |

## D　布局与数据表示

| 查找的概念 | 相关正文 |
|---|---|
| D1 TTGIR 与初始布局 | [TTGIR 与分布式值](./layouts/ttgir.md) |
| D2 分布式寄存器布局 | [Blocked 与 Slice 布局的元素分布](./layouts/blocked_slice.md) |
| D3 共享内存布局 | [Shared 布局、Bank 与 Swizzle](./layouts/shared.md) |
| D4 矩阵操作数布局 | [矩阵操作数与累加器片段](./layouts/matrix_fragments.md) |
| D5 Linear Layout | [Linear Layout 的映射与组合](./layouts/linear.md) |
| D6 布局转换与成本 | [布局转换的通信与成本](./layouts/conversions.md) |
| D7 显式布局控制 | [用 Gluon 显式控制布局](./layouts/explicit_layouts.md) |

## E　程序分析与优化合法性

| 查找的概念 | 相关正文 |
|---|---|
| E1 地址与范围分析 | [AxisInfo：从索引表达式推导地址事实](./analysis/axis_info.md) |
| E2 访存布局选择 | [Coalesce：把地址连续性变成访存布局](./analysis/coalescing.md) |
| E3 布局传播与重计算 | [布局传播、转换消除与重算](./analysis/layout_propagation.md) |
| E4 别名与区域 | [存储别名、访问区域与生命周期](./analysis/alias_liveness.md) |
| E5 生命周期与存储复用 | [存储别名、访问区域与生命周期](./analysis/alias_liveness.md) |
| E6 依赖与同步分析 | [依赖、屏障与异步完成](./analysis/synchronization.md) |

## F　计算调度与算法实现

| 查找的概念 | 相关正文 |
|---|---|
| F1 分块、循环变换与映射 | [分块、循环变换与计算位置](./scheduling/loops.md) |
| F2 融合、物化与重算 | [算法划分、融合与不规则工作](./design/algorithm_boundaries.md) · [布局传播、转换消除与重算](./analysis/layout_propagation.md) |
| F3 并行归约与扫描 | [并行归约的分层实现](./scheduling/reduction.md) · [并行扫描与有序前缀](./scheduling/scan.md) |
| F4 矩阵实现与操作数优化 | [矩阵指令选择与操作数准备](./codegen/matrix.md) |
| F5 工作分配与负载均衡 | [Program 调度、Persistent 与负载均衡](./scheduling/work_distribution.md) · [Grouped GEMM](./irregular/06_grouped_gemm.md) |

## G　存储规划与寄存器资源

| 查找的概念 | 相关正文 |
|---|---|
| G1 片上存储分配 | [片上空间分配与复用](./memory/allocation.md) |
| G2 搬运与缓冲 | [数据搬运与多缓冲协议](./memory/buffering.md) |
| G3 寄存器压力与溢出 | [寄存器压力、占用与溢出](./memory/registers.md) |
| G4 临时全局存储与跨 kernel 数据 | [跨块结果与临时全局存储](./memory/global_scratch.md) |

## H　循环优化与异步调度

| 查找的概念 | 相关正文 |
|---|---|
| H1 循环与控制流简化 | [分块、循环变换与计算位置](./scheduling/loops.md) |
| H2 软件流水调度 | [软件流水的依赖与阶段调度](./scheduling/pipeline_schedule.md) |
| H3 流水构造与合法性 | [流水展开、尾部与等待](./scheduling/pipeline_expansion.md) |
| H4 任务划分与 Warp specialization | [Warp 专职分工与生产消费协议](./scheduling/warp_specialization.md) |

## I　降低、目标代码与硬件实现

| 查找的概念 | 相关正文 |
|---|---|
| I1 类型与逐元素 lowering | [从分布式块值到线程局部代码](./codegen/local_values.md) |
| I2 访存 lowering | [全局访存的向量化与指令选择](./codegen/load_store.md) |
| I3 通信与归约 lowering | [布局转换的通信与成本](./layouts/conversions.md) · [并行归约的分层实现](./scheduling/reduction.md) · [并行扫描与有序前缀](./scheduling/scan.md) |
| I4 矩阵与低精度 lowering | [矩阵指令选择与操作数准备](./codegen/matrix.md) |
| I5 目标工具链 | [LLVM、目标代码与二进制生成](./codegen/toolchain.md) |

## J　代价模型、搜索与运行时

| 查找的概念 | 相关正文 |
|---|---|
| J1 静态决策与搜索的协作 | [静态编译决策与配置搜索](./tuning_runtime/static_search.md) |
| J2 成本与目标函数 | [代价模型与性能假设](./tuning_runtime/cost_models.md) |
| J3 搜索空间与配置 | [配置搜索、计时与结果缓存](./tuning_runtime/autotuning.md) |
| J4 测量与调优缓存 | [配置搜索、计时与结果缓存](./tuning_runtime/autotuning.md) |
| J5 装载、启动与互操作 | [装载、参数打包与 Kernel 启动](./tuning_runtime/runtime.md) |

## K　现代架构与跨后端

| 查找的概念 | 相关正文 |
|---|---|
| K1 描述符与异步搬运 | [Tensor Descriptor 与异步块搬运](./backends/descriptors.md) |
| K2 Hopper 与 Blackwell | [Hopper 与 Blackwell 的矩阵流水](./backends/hopper_blackwell.md) |
| K3 AMD GPU 后端 | [AMD 后端：Wave、LDS 与 MFMA](./backends/amd.md) |
| K4 NPU 后端与可移植性 | [Triton-Ascend 与 NPU 编译职责](./backends/npu.md) |

## L　工程方法与综合案例

| 查找的概念 | 相关正文 |
|---|---|
| L1 构建与工具 | [观察产物、缩减输入与定位 Pass](./guides/debugging.md) · [构建 triton-opt 与运行单 Pass](./guides/source_build.md) |
| L2 受控观察与推演 | [用 Gluon 显式控制布局](./layouts/explicit_layouts.md) · [观察产物、缩减输入与定位 Pass](./guides/debugging.md) |
| L3 真实模块修改 | [局部源码修改与正反例](./guides/local_changes.md) |
| L4 算法贯通 | [Softmax：从块表达式到并行归约](./cases/softmax.md) · [GEMM：布局、矩阵指令与流水贯通](./cases/gemm.md) · [Attention：在线归约、融合与存储代价](./cases/attention.md) · [单卡 MoE](./irregular/08_moe_layer.md) |
| L5 综合项目 | [综合项目：布局与通信优化的完整评估](./cases/project.md) |

## 稀疏与不规则专题覆盖

[不规则计算专题](./irregular/index.md)从模型路由和索引出发。核对每个 token 的去向时可以直接读[分发与合并](./irregular/04_dispatch_combine.md)。涉及跨设备的工作分工时，继续看[专家并行](./irregular/10_expert_parallelism.md)与[通信计算融合](./irregular/11_device_communication.md)。
