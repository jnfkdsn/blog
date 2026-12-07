---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 9
title: Inductor 优化与源码专题
updated: 2026-11-28
---

# Inductor 优化与源码专题

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

前八章跟随 `torch.compile` 从 Python 走到可调用程序。本专题沿着 Inductor 处理程序的顺序，观察一次优化在什么表示上作出决定，下一阶段拿到什么，以及 GPU 最后执行了什么。

## 编译流程与优化位置

下面是一段 GPU 计算从 Dynamo 进入 Inductor 后的去向。沿图向下读，每一行都标出该阶段处理的对象、会作出的选择，以及交给下一步的结果。训练时，AOT 还会把前向图和反向图分别交给后端。

> **入口　Dynamo 捕获的 FX 图**<br>
> ↓ **早期 FX Pass**　在[高层算子仍可辨认时改写子图](./pre_grad.md)，例如满足条件的卷积与 BatchNorm → 改写后的 FX 图。<br>
> ↓ **AOT 与联合图改写**　函数式化、算子分解；训练中决定[哪些值留给反向、哪些重算](./aot_joint.md) → 推理图，或分开的前向图与反向图。<br>
> ↓ **Post-grad FX Pass**　在交付给后端的图上[匹配算子和连接](./post_grad.md)，替换子图、清理冗余 → 供 Lowering 遍历的 FX 图（U4 将练习编写自定义规则）。<br>
> ↓ **GraphLowering**　按节点把 FX 运算译成逐元素表达式、归约、buffer 或外部调用。在这里决定[中间值是否物化](./01_realization_and_fusion.md#materialization)、[归约是否拆层](./02_reduction_codegen.md#split)，矩阵乘还会形成[实现候选](#gemm-plan) → 带有读写关系的计算。<br>
> ↓ **Scheduler**　从计算的读写[建立依赖](./scheduler.md#从操作到依赖图)，决定[生产者怎样和消费者融合](./scheduler.md#第二节-纵向融合)、[独立分支能否合并](./scheduler.md#第三节-横向融合)，再[重排节点以降低峰值显存](./scheduler.md#第四节-降低峰值显存的节点重排) → 有序的节点与融合组。可在这里评估模板与下游逐元素计算一起执行的候选（U3 规划）。<br>
> ↓ **代码生成**　将组内计算写成 kernel，决定[归约方向是一次覆盖还是循环读取](./02_reduction_codegen.md#looped)；wrapper 安排输出存储、库调用和 kernel 启动 → kernel 源码与调用代码。<br>
> ↓ **编译、装载与运行**　Triton 编译 kernel，启动配置可按候选计时选择并复用；满足条件时可录制 CUDA Graph（U5 规划）→ 宿主拿到可调用对象，传入张量即可执行。

[流程导读](./pipeline.md#map)展开各阶段的实现与交接；[调试入口](./pipeline.md#exports)列出对应的日志和导出方式。已知程序慢在哪里时，也可以[按开销反查机制](#cost-index)。

<a id="mainline"></a>

## 当前主线怎样选择

从 GraphLowering 到代码生成，同一段程序会先后变成调度器的输入、排好顺序的计算和最终 kernel。阅读时可以带着同一个值向下走：五输入之和在哪里被登记为一项计算？哪些消费者跟它在同一组？生成的代码最后将哪些结果写出？

[Dynamo 捕获](../../02_capture.md)和[特化条件](../../03_specialization.md)决定哪张 FX 图进入后端。读完 U0 的观察工具，按后端的编译顺序读 **① Pre-grad → ② AOT 与联合图 → ③ Post-grad → ④ GraphLowering → ⑤ Scheduler → ⑥ 代码生成**。其中 ④、⑤ 共用 U1 实验，⑥ 的行归约使用 U2。U0、U1、U2 是实验单元编号。后续规划中的 GEMM 是跨阶段案例，从 Lowering 的实现候选一直追到最终 kernel。

<a id="units"></a>

## 单元顺序

| 单元 | 教材状态 | 核心问题与实践目标 |
|---|---|---|
| [流程导读：阶段、产物与优化位置](./pipeline.md) | 已有正文与产物阅读任务 | 先知道各阶段交接什么，再把一项优化放回整个流程 |
| [U0：观察工具链与 GPU 带宽测量基准](../00_observability_and_measurement.md) | 已有正文与实验 | 提取融合前后 IR 与 `WhyNoFuse` 日志，避开 L2 热缓存与配置重编译陷阱，建立本机 DRAM 带宽参照 |
| [① Pre-grad 与高层算子改写](./pre_grad.md) | 已有正文、CPU 实验 | 推导 Conv–BN 参数变换，改变卷积消费者数，检查规则是否匹配 |
| [② AOT 与联合图划分](./aot_joint.md) | 已有正文、训练图实验 | 沿一条反向依赖比较保存与重算，从真实的前向输出和反向输入识别划分结果 |
| [③ Post-grad 与交给 Lowering 的 FX 图](./post_grad.md) | 已有正文、GPU 实验 | 切换 Softmax 图规则，对照两份图，再追踪节点顺序如何影响后续调度 |
| [④ GraphLowering 中的表达式与物化](./01_realization_and_fusion.md) | 已有正文与 U1 实验 | 根据消费者、读取数与表达式大小预测内联或物化，再比较保存与重算的代价 |
| [⑤ Scheduler 的调度与优化](./scheduler.md) | 已有正文、源码与实验 | 从读写依赖建立执行顺序，再看[纵向融合](./scheduler.md#第二节-纵向融合)、[横向融合](./scheduler.md#第三节-横向融合)和[降低峰值显存的节点重排](./scheduler.md#第四节-降低峰值显存的节点重排) |
| [⑥ Triton 代码生成与行归约（U2）](./02_reduction_codegen.md) | 已有正文、GPU 参考结果与读码练习 | 同一行由几个实例承担、每个实例分几轮读取？用同形状对照解释并行度、循环与启动成本 |
| U3：矩阵乘模板、库选择与 Epilogue | 计划，待编写 | 沿 [GEMM 案例](#gemm-plan)追踪候选、输出阶段融合与最终调用 |
| U4：实现图级替换规则 | 自定义规则实践待编写 | 接续阶段 ③，自行注册一条规则，构造匹配、拒绝与语义验证用例 |
| U5：CUDA Graphs 与显存规划 | 计划，待编写 | 用时间线区分启动、计算与等待，分析 buffer 生命周期及峰值显存 |
| U6：模型块综合分析 | 计划，待编写 | 按问题选择 MLP、CNN 或 Transformer 等模型块，定位热点、追踪优化并验证一项改进 |

<a id="gemm-plan"></a>

## U3 规划：追踪同一个矩阵乘的输出

`torch.relu(x @ w + b)` 的已有对照中，wrapper 先调用 `extern_kernels.mm` 写出矩阵乘结果，随后一个 Triton kernel 读这个结果，加上 `b` 并执行 ReLU。由此可以提出一个贯穿 U3 的问题：能否在 GEMM 写出每个输出块之前就完成加法和激活？[库调用对照代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/linear_relu/output_code.py)

U3 将从同一张图出发，在 Lowering 的 [`tuned_mm`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/kernel/mm.py#L327) 中找出库与模板候选。随后跟踪 Scheduler 怎样判断哪些候选可以把加法和激活接入 GEMM 的输出阶段（epilogue）。最后对照入选实现的 wrapper 和 kernel，定位矩阵乘结果第一次写回的位置。在相同输入、精度和数值检查下比较整段耗时，才能判断省掉中间读写是否值得改变 GEMM 实现。现有产物提供库调用基线，模板侧的验证留在 U3 实验中。

<a id="coverage"></a>

## 内容覆盖与讲解深度

这里记录的是本 GPU 优化专题的教材覆盖情况。前八章提供系统流程和基本机制的前置知识；本专题继续要求把优化决定、源码、产物和实验联系起来。

- **已深入展开**：在写明的范围内，提供原理、判断依据、代价、关键实现、产物对照和任务，可以沿正文追踪并检验一项决定。
- **仅概览**：已有概念说明、代表案例或局部策略练习，后续还需补足算法推演、实现路径或系统实验。
- **待补充**：尚未形成相应讲解单元，下面注明后续归属。

状态描述教材内容，个人阅读与实践进度另行记录。深度按具体机制标注，例如“普通 GPU 路径的物化判断”已经展开，其 CPU 策略和其他触发路径仍有后续研究内容。

| 具体主题 | 主要阶段 | 当前深度 | 已有内容与入口 | 后续需要补充 |
|---|---|---|---|---|
| Pipeline 与观察点 | 全流程 | **总览已展开** | [流程导读](./pipeline.md)：阶段交接、训练与推理分支、产物追踪 | 具体规则沿各单元深入 |
| 观察产物与性能比较 | 图、调度、代码生成与运行 | **已深入展开** | [U0](../00_observability_and_measurement.md)：FX、调度 IR、生成代码、配置生效条件与计时口径 | 结合后续热点增加 profiler 与硬件计数器分析 |
| Pre-grad 高层模式与合法性 | Pre-grad | **Conv–BN 已展开** | [代数推导与两个消费者对照](./pre_grad.md) | 其他匹配形式、参数冻结与不同设备的性能比较 |
| AOT 前反向划分 | AOT / joint graph | **保存与重算已展开** | [从 sigmoid 训练图追踪跨边界的值](./aot_joint.md) | 划分器成本估计、更多联合图优化 |
| Post-grad 子图替换与局部性 | Post-grad | **Softmax 匹配与节点顺序已展开** | [GPU 图改写与 FX 重排](./post_grad.md) | U4 自定义规则、其他匹配及语义验证 |
| 普通 GPU 表达式内联与物化 | Lowering；结果继续受融合影响 | **已深入展开** | [U1 物化规则](./01_realization_and_fusion.md#materialization)与[物化成本实验](./01_realization_and_fusion.md#cost)：复用阈值、表达式切分、源码与重算成本实验 | 物化的其他触发路径、布局和视图的影响；归入 U1 进阶内容 |
| 同位置逐元素与行归约的纵向融合 | Scheduler → 代码生成 | **已深入展开** | [Scheduler 的融合决策](./scheduler.md#第二节-纵向融合)：读写依赖、错位读取反例、Softmax 产物及关键判断 | 融合顺序改变后续候选的系统实验 |
| 普通逐元素分支的横向融合 | Scheduler → 代码生成 | **原理与策略练习已展开** | [共享读取与候选取舍](./scheduler.md#第三节-横向融合)与[策略练习](./scheduler.md#横向融合策略练习)：共享量与读写量、筛选依据、正反对照 | 不同优先级和共享数据规模下的收益对照 |
| 转置与循环重排 | Scheduler 的循环匹配与后端生成 | **转置案例已展开** | [使读写对齐的循环重排](./scheduler.md#第五节-使读写对齐的循环重排)：转置坐标推演、循环重排与融合、生成代码及配置对照 | 通用重排算法、适用条件、GPU 布局和访问效率；衔接 U1 进阶与 U2 |
| 索引反演 | Scheduler 的融合判断 | **待补充** | 当前仅列为研究方向 | 推导索引对应关系、适用条件与失败案例；归入 Scheduler 的融合扩展 |
| 混合归约融合 | Scheduler → 后端代码生成 | **行列求和案例已展开** | [不同方向的归约融合](./scheduler.md#第六节-不同方向的归约融合)：共享输入块、行和与列部分和、workspace 及后续汇总 | 更多归约类型、分块选择与形状变化实验 |
| 连续行归约的 Triton 代码生成 | Lowering 拆分 → 分块与代码生成 → 启动配置 | **已深入展开** | [U2](./02_reduction_codegen.md)：归约轴、尾部 mask、persistent 与 looped 的代码和选择、跨实例 split；六组 GPU 产物和读码练习 | 配置候选与计时选择已概览；非连续布局、cooperative reduction 和寄存器压力测量可继续深入 |
| 矩阵乘、卷积及模板选择 | 图级改写 → Lowering 候选 → 调度、生成与调优 | **待补充** | [流程导读](./pipeline.md)标出所在阶段；已有库调用实验保留为后续对照资料 | [U3 规划](#gemm-plan)围绕同一 GEMM 比较库与模板候选、输出阶段融合和整段耗时；padding、卷积留作扩展 |
| CUDA Graphs 与主机端开销 | 调度及调用生成 → 运行时包装 | **待补充** | U0/U1 提供 kernel 数量与时间的观察基础 | U5 展开调用时间线、CPU 发射开销与 CUDA Graphs 的使用条件 |
| 降低峰值的节点重排 | Scheduler | **原理与候选估算已展开** | [节点重排](./scheduler.md#第四节-降低峰值显存的节点重排)：推算 buffer 活跃期，对照 CPU 编译器的候选估计 | GPU 上实测已分配显存及其与调度估计的差异 |
| 存储复用与运行时峰值 | 包装代码与运行时 | **待补充** | [流程导读](./pipeline.md)说明最后一次使用信息如何交给 wrapper | U5 展开存储规划与分配器测量，训练重计算另与 AOT 图划分衔接 |

**编译时间与缓存复用**也需要单独研究，例如编译产物缓存和自动调优结果复用；当前列为待补充扩展。动态形状与特化、训练保存与重算、CPU 代码生成、量化/低精度、分布式通信重叠也保留为后续方向。它们分别关联图与形状分析、AOT、目标后端或调度运行环节，选入具体任务后再展开相应覆盖表。

<a id="cost-index"></a>

## 按开销查阅优化

同一项优化可以同时改变读写量和启动次数。例如，融合后少写一个中间数组，也可能少发射一个 kernel。下表按要排查的开销定位实现，具体展开程度见[覆盖表](#coverage)。

| 目标开销 | 核心手段 | 关键源码位置（`torch/_inductor/`） |
|---|---|---|
| 显存读写带宽 | Lowering 表达式内联与物化阈值；纵向、横向与混合归约融合；索引反演 | `ir.py`、`graph.py`、`scheduler.py`、`choices.py`、`dependencies.py` |
| 单 Kernel 执行效率 | 1D/2D Tiling、Persistent 与 Looped 归约、Split Reduction、配置启发式 | `ir.py`、`codegen/simd.py`、`codegen/triton.py`、`runtime/triton_heuristics.py` |
| 矩阵乘与卷积算力 | cuBLAS 库调用与 Triton 模板选择、`max-autotune`、Epilogue 融合、对齐 Padding | `select_algorithm.py`、`kernel/mm.py`、`fx_passes/pad_mm.py` |
| 图级冗余计算 | 子图模式匹配替换（如手写 Attention 替换为 SDPA）、图规范化 | `pattern_matcher.py`、`fx_passes/joint_graph.py`、`fx_passes/post_grad.py`、`fx_passes/fuse_attention.py` |
| 启动与主机端开销 | 减少 Kernel 数量、CUDA Graphs 树管理、小算子合并 | `cudagraph_trees.py`、`compile_fx.py` |
| 峰值显存占用 | 拓扑重排缩短活跃期、Buffer 池化复用、重计算划分 | `memory.py`、`codegen/wrapper.py`、`torch/_functorch/partitioners.py` |

性能比较先报告耗时与加速比。带宽型案例再用**按任务数据量归一化的有效带宽**辅助解释：共同的输入/输出字节数除以实测中位耗时。实际 DRAM 吞吐量由硬件计数器测量；矩阵乘还可使用有效 TFLOPS。

## 固定实验环境

前八章的示例使用 PyTorch 2.7.1 CPU 环境。本专题按下列版本定位源码。Conv–BN 规则、AOT 训练图与峰值估计实验可在 CPU 运行，Softmax 规则对照和 U0 至 U2 的 GPU 实验使用下列设备。

- **硬件**：NVIDIA GeForce RTX 4060 Laptop GPU（Ada Lovelace `sm_89`，24 SMs，32 MiB L2 Cache，8 GiB 显存，WSL2）
- **软件**：Python 3.12.4，PyTorch `2.14.1+cu126`，Triton `3.8.0`，CUDA Runtime `12.6`
- **复现入口**：[实验与参考结果](../reference_results.md)。代码位于本仓库 `examples/pytorch-compiler/inductor/`；选定的 FX、IR、生成代码和测量报告存放在各单元 `results/`，自己的运行输出进入 `runs/`。
