---
order: 40
title: 算子编译器——以 Triton 为主要实现案例
---

# 算子编译器——以 Triton 为主要实现案例

给定一个算子，编译器需要把计算含义和输入约束变成可执行的实现。它既要保证结果符合约定，又要选择分块、并行映射、存储、通信与目标指令。某些决定来自静态分析，某些来自作者或上层编译器提供的算法，另一些通过代价估计和实际测量作出。

这套教材以 Triton 的语言、IR、分析、优化和后端为主要实现案例，研究算子编译器共同面对的问题。可以直接从[块级编程模型](./design/block_programming_model.md)进入。读到中间表示、图优化和框架调用时，再分别对照 MLIR、TVM 和 PyTorch Compiler。CUDA、TensorIR、Linalg、TileLang、Gluon 与 NPU 后端用于比较不同的表达方式和职责分配。

[主题索引](./coverage.md)按机制列出相关正文。[阅读路线](./chapter_plan.md)按前置依赖安排学习。[版本基线](./guides/version_baseline.md)记录源码与实验环境。

## 内容地图

| 研究的问题 | 对应内容 |
|---|---|
| 作者和编译器各自决定什么 | [A 编程模型与编译边界](./coverage.md#a-编程模型与编译边界) |
| 哪些结果与访问行为必须保持 | [B 语言、数值与内存语义](./coverage.md#b-语言、数值与内存语义) |
| 怎样得到可分析和变换的程序 | [C 特化、前端与中间表示](./coverage.md#c-特化、前端与中间表示) |
| 数据由谁持有，怎样表示其位置 | [D 布局与数据表示](./coverage.md#d-布局与数据表示) |
| 编译器能证明哪些性质，怎样据此优化 | [E 程序分析与优化合法性](./coverage.md#e-程序分析与优化合法性) |
| 计算怎样分块、融合和分配给执行单元 | [F 计算调度与算法实现](./coverage.md#f-计算调度与算法实现) |
| 数据放在哪里，何时可以复用空间 | [G 存储规划与寄存器资源](./coverage.md#g-存储规划与寄存器资源) |
| 怎样重叠计算和搬运，怎样保证顺序 | [H 循环优化与异步调度](./coverage.md#h-循环优化与异步调度) |
| 实现决定怎样成为目标指令 | [I 降低、目标代码与硬件实现](./coverage.md#i-降低、目标代码与硬件实现) |
| 怎样比较候选、测量选择、缓存并启动 | [J 代价模型、搜索与运行时](./coverage.md#j-代价模型、搜索与运行时) |
| 换硬件后哪些决定需要重新考虑 | [K 现代架构与跨后端](./coverage.md#k-现代架构与跨后端) |
| 怎样定位、修改和验证真实编译器 | [L 工程方法与综合案例](./coverage.md#l-工程方法与综合案例) |
| 模型路由怎样变成不规则索引、矩阵任务、专家并行与通算融合 | [稀疏与不规则计算十一章](./irregular/index.md) |

这些问题在一次编译中互相影响。例如，增大一个 GEMM 的块可以增加数据复用，也会延长值的活跃区间、占用更多寄存器与片上空间。于是调度选择需要资源估计，候选配置需要合法性检查，实际测量又会影响下一次选择。课程会在单个机制讲清以后，通过访存、归约、矩阵计算和软件流水把这些关系串起来。

## 阅读与实践入口

正文按十二组问题归档，按[阅读路线](./chapter_plan.md)的阶段学习。先读[块级编程模型](./design/block_programming_model.md)、[编译任务与过程](./design/compiler_tasks.md)和[DSL 设计](./design/programming_models.md)，再进入语义、TTIR 与布局。

| 内容 | 入口 |
|---|---|
| 编程模型与语义 | [设计](./design/index.md)、[类型、地址与数值](./semantics/index.md) |
| 表示与证明 | [前端与 TTIR](./frontend/index.md)、[布局](./layouts/index.md)、[程序分析](./analysis/index.md) |
| 执行实现 | [调度](./scheduling/index.md)、[存储](./memory/index.md)、[代码生成](./codegen/index.md) |
| 性能与目标差异 | [搜索与运行时](./tuning_runtime/index.md)、[现代架构与后端](./backends/index.md) |
| 实践 | [工具指南](./guides/index.md)、[Softmax / GEMM / Attention 与项目](./cases/index.md) |
| 不规则算法贯通 | [Transformer / MoE / Gather-Scatter / Grouped GEMM / 块稀疏](./irregular/index.md) |

[局部任务](./guides/local_changes.md)保留需要你实现的关键判断。[验证记录](./guides/validation.md)说明哪些材料经过原生工具、离线编译或设备检查；章节已编写与个人已掌握分别记录。

已有课程可以按问题回查。

- [GPU 架构](../../hardware/gpu/index.md)提供线程、warp、存储与异步执行基础。
- [MLIR](../mlir/index.md)提供 SSA、方言、改写、分析与转换基础。
- [TVM](../tvm/index.md)用于对照计算表示、显式调度和搜索。
- [PyTorch Compiler](../pytorch-compiler/index.md)用于对照图编译与 kernel 编译的交接。
- [Softmax](../../../posts/softmax.md)、[CUDA GEMM](../../../posts/GEMM.md)与[Triton GEMM](../../../posts/triton_gemm.md)提供算法实现的已有笔记，统一版本的贯通实现见上述案例入口。

## 实现与资料

主线采用 Triton v3.8.0，源码与安装包的核对结果见[版本记录](./guides/version_baseline.md)。后端专题各自记录型号、软件版本和验证范围。目录内容由编译问题组织，具体 Pass 和函数提供实现证据。[Triton 3.8.0 源码](https://github.com/triton-lang/triton/tree/c01b6774b1865984607d89d89d3a10833de92037) · [官方教程](https://triton-lang.org/main/getting-started/tutorials/index.html)
