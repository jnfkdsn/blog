---
order: 9
title: Inductor 优化与实现
updated: 2026-12-14
---

# Inductor 优化与实现

Inductor 接收张量计算图，逐步决定保留哪些计算、怎样访问数据、采用哪种实现、如何安排执行，以及怎样复用存储和编译结果。本专题按这些决定发生的阶段组织，目标是读懂优化依据，并能修改一项判断、验证正确性和性能。

可以沿[一次编译](./pipeline.md)看计算图怎样走到调用代码，也可以直接从下面的阶段进入。查找某项优化可用[主题索引](./coverage.md)。旧版材料保存在[归档](./archive/index.md)。

## 一、编译流程

[流程与观察点](./pipeline.md#map)说明各阶段交接的表示，并把主要优化写在相应位置。训练时，AOT 划分出的前向图和反向图各自继续走后端编译。部分优化会跨阶段继续作决定，例如 GEMM 的候选选择、epilogue 融合和调优。

```text
Dynamo FX 图
    ↓
① Pre-grad：Normalization、分支批量化、split/cat 整理、高效 Conv–BN
    ↓
② AOT / Joint graph：常量与模式改写、保存与重算、前反向划分
    ↓ 推理图，或分别编译的前向图与反向图
③ Post-grad：FX 局部性调整、冗余清理、子图替换、原地更新恢复
    ↓ 整理后的 FX 图
④ GraphLowering：内联与物化、视图与布局、归约拆分、库/模板候选
    ↓ 计算、存储及外部调用的表示
⑤ Scheduler：依赖与候选、融合收益、循环变换、模板融合、峰值调度
    ↓ 有序的节点与融合组
⑥ Codegen：迭代映射与分块、索引与 CSE、归约组织、配置调优
    ↓ kernel 源码与宿主调用代码
⑦ 存储与运行：buffer 复用、内存池、编译缓存、CUDA Graphs
    ↓
可调用程序
```

## 二、章节安排

例如想知道一个临时值为什么写进了内存，可以先看第 ④ 章的物化选择，再查第 ⑤ 章有没有把读写它的操作合并，最后在第 ⑦ 章核对实际分配。

| 章节 | 重点优化与决定 | 阅读和实践材料 |
|---|---|---|
| [① Pre-grad：高层图改写](./01_pre_grad.md) | Normalization、独立分支批量化、split/cat、高效 Conv–BN | 规则前后图、CPU 与 GPU 对照 |
| [② AOT 与联合图优化](./02_aot_joint.md) | 常量折叠、Attention 识别、矩阵 padding、保存与重算 | 常量正反例、前反向图、Attention 与 padding 产物 |
| [③ Post-grad：面向后端的图优化](./03_post_grad.md) | 局部性重排、无效操作清理、子图替换、reinplace | clone/别名、索引更新、ReLU 模式的规则实验 |
| [④ GraphLowering：计算与存储选择](./04_lowering.md) | 内联与物化、视图和复制、布局约束、归约分层、库/模板选型 | U1/U2 案例、转置视图与复制、GEMM 候选 |
| [⑤ Scheduler：调度与组合优化](./05_scheduler.md) | 候选优先级、纵向/横向融合、循环与索引匹配、epilogue、峰值顺序、混合归约 | 融合正反例、模板生成代码、峰值换序对照 |
| [⑥ Kernel 生成与调优](./06_kernel_codegen.md) | 迭代映射、分块、索引化简、CSE、归约组织、配置搜索 | 范围化简、实际配置及寄存器/shared-memory、候选计时 |
| [⑦ 存储规划与运行集成](./07_memory_runtime.md) | buffer 复用、内存池、编译与调优缓存、CUDA Graphs | wrapper 分配、四进程缓存对照、重放事件与计时 |

查实验输入和结果可用[实验索引](./reference_results.md)。正文中的结构对照、数值检查和性能测量分别支持对应结论。

<a id="mainline"></a>
<a id="units"></a>

## 三、阅读与实践

熟悉从图捕获到调用代码的推理流程就能进入。需要补基础时读[前六章](../index.md)，涉及联合图与反向值时接[第 8 章](../08_training.md)，处理提前部署时再看[第 7 章](../07_export_aot.md)。运行实验先查[观察工具](./00_observability_and_measurement.md)与[日志和导出](./pipeline.md#exports)。

U0、U1、U2 继续作为现有实验目录名。U1 的物化案例归属第 ④ 章、融合案例归属第 ⑤ 章；U2 的归约拆分归属第 ④ 章，kernel 内的归约组织归属第 ⑥ 章。实验名称只用于寻找程序和结果。

第 ②—⑦ 章各选了一条具体源码路径。沿正文中的输入和中间状态代入判断，再对照实际产物：

| 章节 | 源码判断路径 | 本轮练习 |
|---|---|---|
| [② 保存与重算](./02_aot_joint.md#source-decision) | 重算约束 → 保存权重 → 最小割 → 前后向接口 | 修改一小段保存策略，核对梯度与保存集合 |
| [③ 局部性重排](./03_post_grad.md#source-decision) | 反向遍历 → 使用者集合 → 修改区域 → 移动节点 | 代入单/多使用者，推演移动位置 |
| [④ 物化选择](./04_lowering.md#source-decision) | FX 使用者数 → 表达式计数 → 阈值 → 登记 buffer | 核对三、四、五输入的判断 |
| [⑤ 纵向融合](./05_scheduler.md#source-decision) | 读写匹配 → 剩余依赖 → 接受或拒绝 | 追踪同位置、相邻位置和原子写 |
| [⑥ 配置生成](./06_kernel_codegen.md#source-decision) | 提议 XBLOCK → 元素数/范围筛选 → 默认策略或测量 | 扩大一小组候选，检查实际编译与选择 |
| [⑦ 存储复用](./07_memory_runtime.md#source-decision) | 释放入表 → 兼容 key → 峰值判断 → ReuseLine | 把生成 wrapper 对应到分配与释放记录 |

两项局部实现共用 [practice.py](../../../../../examples/pytorch-compiler/inductor/stages/practice.py)，待完成代码放在 [local_policies.py](../../../../../examples/pytorch-compiler/inductor/stages/exercises/local_policies.py)。其他小节的改输入、改配置与旧 U1/U2 实现任务作为可选加深，按需要选择；已完成的练习直接复用结论。

<a id="gemm-plan"></a>

贯通案例在相应机制讲清后安排：

- **GEMM + bias + activation**：从图改写和布局出发，跟踪库与模板候选、epilogue 融合、调优与最终调用。比较整段耗时，并保留一个融合收益不足的形状。
- **训练图的存储开销**：比较保存集合、重算、节点顺序和 buffer 复用，分别观察计算量、调度估计及运行时峰值。
- **模型块优化**：选择一个实际热点，追到源码中的决定，修改后核对数值、生成代码和测量结果。

跨阶段案例复用各章已经解释的机制，集中回答多个决定如何相互影响。

<a id="coverage"></a>
<a id="cost-index"></a>

<span id="四、覆盖范围与材料状态"></span>

## 四、从一个现象回查几个阶段

例如在生成代码里看不到预期的临时数组，可以先查[计算与存储表示](./coverage.md#lowering)，确认这个结果有没有独立物化。若有，再查[调度](./coverage.md#scheduler)是否把生产者和使用者放进同一段循环。最后回到[存储规划](./coverage.md#runtime)，看它是否借用了一块不再使用的空间。

## 五、环境与查阅入口

现有 GPU 参考结果采用 Python 3.12.4、PyTorch `2.14.1+cu126`、Triton `3.8.0`，设备为 RTX 4060 Laptop GPU。源码定位使用 commit `5c4886908584029761b579af026dcfb627c84070`。新实验记录各自使用的版本与设备。

- [实验与参考结果](./reference_results.md)：已有脚本、IR、生成代码与测量记录。
- [旧版归档](./archive/index.md)：八篇历史文档及复用范围。
