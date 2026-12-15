---
order: 5
title: Blackwell SM100：矩阵计算、TMEM 与协作执行
updated: 2026-11-24
---

# Blackwell SM100：矩阵计算、TMEM 与协作执行

现代矩阵内核同时推进三件事：准备下一块输入，计算当前块，处理已经完成的输出。上一章解释了搬运与计算如何重叠；进入 Blackwell，还需要重新理解矩阵结果的存放位置，以及发起计算的线程与真正完成计算的硬件之间的关系。

本章以 **B200 所属的 SM100 架构路径**为具体对象。先把 shared memory、Tensor Core、Tensor Memory 和普通寄存器放在同一条数据通路上，再沿一个 GEMM 输出块解释分配、累加、等待和后处理。最后讨论双 CTA 协作与块缩放低精度如何改变资源安排。

Blackwell 包含不同指令目标：B200 的计算能力为 10.0，RTX 50 系列为 12.0。本章的 `tcgen05` 和 TMEM 以所讨论的 SM100 目标为范围，其他产品按各自指令与资源规格查阅。[NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)

## 1. 三种片上存储的分工

先选择最容易追踪的一条路径：A、B 都由全局存储搬入 shared memory，矩阵乘加把部分和留在 TMEM，后处理再将需要的结果读到普通寄存器。

![SM100 的输入、累加与后处理路径](./images/blackwell-data-path.svg)

这是选定 GEMM 路径的教学简图，箭头表示数据移动。shared memory 保存准备好的输入块；TMEM 保存持续累加的矩阵结果；普通寄存器服务线程自己的地址计算、控制和后处理。实际指令还允许部分其他输入组织，例如 A 来自 TMEM，但 B 与结果的位置仍受指令形式约束。[CUTLASS 的 tcgen05 编程说明](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html)

三个位置各有用途：shared memory 供给矩阵输入，TMEM 保存大量部分和，线程寄存器承接结果并执行后续标量或向量处理。

为什么部分和值得专门安排？一个 128×128 的 FP32 输出块有 16,384 个数，逻辑容量为 64 KiB；128×256 则为 128 KiB。普通寄存器还要保存线程的其他状态。将矩阵累加结果交给专门存储，可以改变寄存器压力的分布，但同时多出了一项需要分配、管理和回收的资源。

## 2. TMEM 的布局与分配

<div class="source-figure">

![NVIDIA PTX 文档中的 Tensor Memory 二维布局与地址字段](./images/blackwell-tmem.png)

</div>

图源：[NVIDIA PTX：Tensor Memory](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)。这里采用文档对 `sm_100a/sm_100f` 的说明，图中的 lane 是 TMEM 的行坐标。

TMEM 的存储网格有 128 行、512 列，每格 32 bit，总量为 `128 × 512 × 4 = 256 KiB`。它的地址以 lane 和 column 描述，通过对应的 TMEM 指令访问。矩阵与读取指令分别规定这些位置怎样分布给参与线程。

TMEM 按列分配，基本粒度为 32 列，申请列数还需满足规定的二次幂条件。每列包含全部 128 行，所以计算占用量时，需要一起考虑矩阵布局、对齐和分配粒度。已申请的 TMEM 要在内核结束前显式释放。

按直接行列对应，128×128 FP32 结果使用 128 列、共 64 KiB。保留两块结果就需要两份累加空间；资源预算还要加上 A、B 缓冲，并按实际指令布局检查。

## 3. 一个输出块的完整生命周期

现在计算一个固定的 `Ctile = Atile × Btile`，沿 K 分成多轮。输出逻辑块固定，A、B 的当前输入块每轮变化。

首先为输入准备共享存储槽，为部分和准备 TMEM。第一次乘加需要建立正确初值：计算纯 `A×B` 时，使用允许忽略旧累加内容的指令形式，或按实现要求初始化；不能把刚分配的 TMEM 当作已经含有零。

随后每轮完成三个相互关联的动作：输入搬运到位；矩阵指令消费本轮输入；部分和在原来的 TMEM 区域继续累加。推进 K 只更换输入贡献，不重置已累计的输出。最后一轮结束后，才得到可以送去最终激活的结果。

```text
准备输入槽与 TMEM
    ↓
对每个 K 块：等输入就绪 → 发起 MMA → 保留部分和
    ↓
确认本输出块的全部 MMA 完成
    ↓
从 TMEM 读取结果，并等待读取完成
    ↓
bias / 激活 / 类型转换 → 写回输出
    ↓
在最后一次使用之后回收资源
```

上面按语义顺序展示执行过程。实际 PTX 还需配置描述符、fence、barrier 与参与线程，可对照 [NVIDIA Blackwell GEMM 示例](https://github.com/NVIDIA/cutlass/blob/main/examples/70_blackwell_gemm/70_blackwell_fp16_gemm.cu)查看这些职责的组合。

例如两个 K 块对某个输出的贡献是 −3 和 5。完整累加后 ReLU 得到 2；若第一块后就把负部分和截成零，最终会错误地得到 5。专用存储与异步执行改变的是工作如何完成，不能改变这个数值依赖。

## 4. 发出指令与完成工作

一个线程可以发起 `tcgen05.mma`，将矩阵计算命令交给 Tensor Core。操作数准备、TMEM 管理和结果读取分别遵守各自的线程参与要求。

这里至少有三个不同的完成条件：

| 条件 | 允许的下一步 | 尚未解决的问题 |
|---|---|---|
| TMA 等输入搬运完成，且对消费者可见 | 矩阵单元读取当前共享输入 | 矩阵结果还没有因此完成 |
| 对当前数据的 MMA 已完成 | 按协议读取结果；相应输入不再被该 MMA 使用 | 从 TMEM 发出的读取本身仍可能在途 |
| TMEM 读取完成 | 普通线程使用读到的寄存器值 | 输出写回和其他消费者可能仍未结束 |

`tcgen05` 提供提交完成通知和与 `mbarrier` 配合的机制，TMEM load/store 又有对应的等待要求。具体实现需要确认通知覆盖哪一批工作、谁等待、当前 barrier 是哪一轮。一个普通线程屏障不能自动替代所有异步引擎的完成协议。[PTX 第五代 Tensor Core 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensorcore-5th-generation-instructions)

双缓冲包含两个等待方向：消费者等待输入就绪，生产者等待旧输入消费完毕后再覆盖。TMEM 同样在最后使用完成后回收。

## 5. 两个 CTA 的矩阵协作

单 CTA 路径便于先理解一份输入与结果。SM100 还支持相应的 `cta_group::2` 矩阵形式，让一个 CTA 对共同完成更大的矩阵工作。

可以把一个输出块沿 M 分给两个 CTA：它们承担不同输出行，仍需要相应的 B 数据。指令规定这对 CTA 的数据分工与协作方式；配合 cluster、搬运布局和多播，可以扩大一次矩阵工作的范围，减少某些重复供数。

这里仍有两个 SM 上各自的存储和资源。不能想象成把两份 TMEM 拼成一个任何线程都能普通寻址的共享数组。每个 CTA 拥有哪部分结果、描述符来自哪里、怎样完成共同操作，都要按双 CTA 指令约定安排。[CUTLASS 双 CTA 的分区示例](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html#partitioning-tensors)

扩大协作范围需要更多驻留资源、合适的块形状和同步。当工作量较小或边界留下大量无效位置时，这些开销可能超过收益，因此要按完成同一份有效计算的总成本比较方案。

同一输出坐标在两个 CTA 中由谁保留，计算完成后哪个 warp 能取回它，可以沿一份具体的 TMEM 分区继续推导。[SM100 的 TMEM 结果与双 CTA 分区](./tensor_core/blackwell_tmem)

## 6. 块缩放低精度的数据通路

块缩放的低精度格式同时保存一组低位宽数值及其尺度。概念上可以写成：

```text
真实值近似为：共享尺度 s × 低位宽数 q
某一段点积：Σ (sA × qA[k]) × (sB × qB[k])
```

若 K 的不同分段使用不同尺度，就要分别对齐各段的尺度与数值，再合并贡献。只搬运 q 而遗漏尺度，或者把尺度按错误的 K 分组解释，会直接改变计算含义。

SM100 支持多种小浮点及块缩放格式，MXFP4、NVFP4 各有尺度、分组和布局规则。选型时逐项核对 [CUTLASS SM100 GEMM 类型表](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。

这项设计用更少的输入字节服务更高的矩阵吞吐，同时要求量化与布局准备正确。它是否改善一个模型，要把输入转换、尺度计算、重排、输出处理与数值误差一起算进去。若每次调用都先付出昂贵的重打包成本，小矩阵可能尚未从更快的乘法中收回这笔开销。

将不同 K 段的 scale 代入同一个点积，就能分别算出换尺度、量化和累加带来的误差。[低精度点积的缩放、截断与分段累加](./tensor_core/low_precision)

## 7. 从硬件分工判断瓶颈

回到第一张图，可以依次检查三个阶段。输入供给不足时，增加矩阵峰值不能消除等待；矩阵计算已很快而后处理很重时，TMEM 读取、寄存器计算与输出写入可能成为新限制；同时保留过多输入槽或累加块时，则可能因 shared memory、TMEM、寄存器或 cluster 资源减少并发工作。

因此，“更多 stage”“更大 tile”“双 CTA”都是有条件的选择。一个资源预算应至少分别列出输入缓冲、累加区域、线程寄存器、参与 CTA 与输出中间状态。它们服务不同阶段，生命周期也不同。

NVLink 连接 GPU，TMA 搬运输入块，TMEM 保存矩阵数据。模型并行需要在芯片内流水之外，继续安排设备间通信与计算重叠。

## 阅读检查与衔接

1. 一个 128×128 FP32 输出块采用本章的直接 TMEM 行列布局。其逻辑累加容量是多少？A、B 的双缓冲是否已包含这部分容量？
2. TMA 已完成写入 shared memory，但对应 MMA 仍在执行。能否覆盖输入槽，或直接读取最终结果？分别缺少哪个保证？
3. 两段点积采用不同的量化尺度。为什么不能把所有低位宽乘积直接累加，再随意乘一个统一尺度？

继续阅读 [AMD CDNA](./cdna)，可以比较另一种以 wavefront、LDS 与 MFMA 组织矩阵计算的设计。比较时继续追踪输入、部分和与依赖，避免把不同架构的名字直接一一替换。
