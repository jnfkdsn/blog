---
order: 4
title: 异步执行与现代 GPU 设计
updated: 2026-11-24
---

# 异步执行与现代 GPU 设计

矩阵单元可以很快消耗一块输入，下一块数据却需要经过地址计算、存储请求和片上写入。若每次都先搬完、再计算，计算单元会反复等待。本章关注现代 GPU 怎样让这些工作重叠，以及重叠以后怎样保持正确的数据依赖。

沿这个问题，可以把 Ampere 的异步拷贝、Hopper 的 TMA 与异步矩阵计算、Blackwell SM100 的 Tensor Memory 联系起来。它们改变搬运与计算的分工，也引入不同的存储和完成条件。下面按机制展开，代际名称只用于明确实际支持范围。

## 1. 串行执行中的等待

GEMM 沿 K 分轮时，每轮先准备一对 A、B 输入，再更新同一批部分和。计算当前轮通常不依赖下一轮输入，因此下一轮搬运有机会与当前计算同时进行。

![沿 K 处理三个输入块的双槽流水示意，搬下一块与计算当前块可重叠](./images/gemm-two-stages.svg)

图按先后顺序排列搬运和计算，重叠区域表示两者可并行进行。每个槽位写好后才能消费，消费结束后才能覆盖；开头要等待首次填充，末尾要完成最后一块计算。

异步重叠需要独立推进的工作、容纳在途数据的空间，以及确认数据就绪和槽位可复用的机制。要区分这两次交接，可以跟着[双缓冲中的数据就绪与槽位复用](./async_pipeline/slot_lifetime)，从一个提前覆盖的像素推回缺失的等待。

## 2. Ampere 的异步拷贝

一种普通装载路径会先把全局数据读入线程寄存器，再由线程写入 shared memory。Ampere 的 `cp.async` 提供全局到共享内存的异步拷贝路径，可以避免这类普通寄存器中转。线程发起拷贝以后，能够继续做不依赖该数据的工作。[Ampere 的异步拷贝说明](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#asynchronous-data-copy-from-global-memory-to-shared-memory)

[Ampere 异步拷贝组与两层供数流水](./async_pipeline/copy_groups)用两个 warp 追踪不同线程提交的组，分别定位等待完成与归还旧槽。

发出拷贝后，程序需要等待完成条件，再读取目标 shared memory。多线程共同搬运时，同步还要覆盖消费者所需的全部数据。

沿用上一章的块，FP16 的 A 为 64×32，B 为 32×64，一对输入共 8 KiB。两个共享槽至少需要 16 KiB，三个则需要 24 KiB。这些空间不包含额外对齐等开销。更多槽位可以把预取推得更远，也可能降低一个 SM 能同时驻留的 block 数。

## 3. 输入就绪与槽位可复用

设 S0、S1 两个槽轮流保存 t0、t1、t2。t0 搬入 S0 后，计算等待“t0 已经就绪”；之后 t2 要覆盖 S0，搬运又等待“t0 的最后一次输入读取已经完成”。这两个等待的方向相反。

| 等待的条件 | 等待方 | 保护的内容 |
|---|---|---|
| 输入搬运完成且可见 | 消费者 | 本轮读取的数据是完整的新块 |
| 旧输入的最后一次读取完成 | 生产者 | 不会覆盖仍被计算使用的块 |
| 所需矩阵计算完成 | 后处理 | 读取的是最终可用的部分和或输出 |

循环复用同一个槽位时，还要分清当前是哪一轮。上一次的“已完成”不能被下一次误用。采用循环 barrier 的实现可以用 phase 等状态区分不同轮次；它与槽位编号一起确定等待的是哪批数据。

假设每块搬运耗时 5、计算耗时 3，同类工作分别串行，两类单元可以完全重叠。三个块串行耗时 24；持续搬运得到输入的时刻为 5、10、15，对应计算可在 8、13、18 完成，合计 18。第三个槽不能突破搬运每 5 个时间单位交付一块的速率。这是理想模型，实际开销还包含发射、同步、资源竞争与首尾处理。

## 4. Hopper：按张量块搬运

Hopper 的 Tensor Memory Accelerator（TMA）把部分多维地址生成与块搬运交给专门硬件。程序提供描述张量布局与传输形式的描述符，发起传输时指定当前块坐标，硬件据此生成相关地址。

<div class="source-figure">

![Hopper TMA 根据张量描述符和块坐标形成多维搬运地址](./images/hopper-tma.jpg)

</div>

图源：[NVIDIA Hopper 架构介绍，Figure 15](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。先看描述张量整体的部分，再看本轮块的位置；二者一起决定传输范围。

TMA 用较少的发起工作描述一块数据的搬运，减少逐线程计算地址和发射指令的工作。描述符规定布局、对齐和传输范围，消费者再从约定的共享内存位置取得输入。

典型的全局到共享 TMA 传输使用能够跟踪事务完成的 barrier。消费者需要等预期传输完成，再读取输入。线程到达同步点与数据已经传完是不同事件，带事务计数的机制用于把它们联系起来。

这种分工支持 **warp specialization**：某些 warp 主要准备与发起数据搬运，另一些主要消费输入并计算。好处是各自可以持续执行对应工作；代价是要合理分配线程资源，并管理两组之间的缓冲与依赖。[Hopper TMA 与线程分工说明](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator)

## 5. 异步矩阵计算与跨块协作

在 Hopper 的相应架构路径上，WGMMA 让四个 warp 组成 warpgroup，共同发起异步矩阵乘加。输入可采用指令规定的共享内存或寄存器形式。发出指令后，结果不一定已经可供普通后处理读取，因此还要管理矩阵工作的提交与完成。[PTX WGMMA 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma)

这时一次流水有两个异步阶段：TMA 准备输入，WGMMA 消费输入并产生结果。TMA 完成只解决前者，不能代替后者的完成保证。计算仍可能读取某个共享槽时，生产者也不能覆盖它。具体实现中的等待和 fence 必须按对应指令契约安排。

多个 block 若使用相同输入，还会遇到更大范围的交换。Hopper 的 thread-block cluster 提供一组可协作的块，distributed shared memory 允许按规定访问集群中其他 block 的共享内存。

<div class="source-figure">

![NVIDIA 比较普通跨块数据交换与 Hopper cluster 内的直接交换路径](./images/hopper-cluster.jpg)

</div>

图源：[NVIDIA Hopper 架构介绍，Figure 12](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，比较图示配置下的跨块数据路径。

多个块需要同一 tile 时，可使用支持的 TMA multicast 路径分发到各目的共享区。选择方案时，一起计算减少的读取、目的存储、生命周期和集群资源需求。

## 6. Blackwell SM100：专用累加存储

此前的 warp 级路径可以沿线程寄存器追踪部分和。在 B200 等 SM100 路径上，Tensor Memory（TMEM）为矩阵计算提供专用的片上存储，`tcgen05.mma` 可以在其中累加结果。这里讨论 SM100，不把这一接口泛化到所有采用 Blackwell 名称的 GPU。[CUTLASS SM100 GEMM 说明](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)

为什么专门关心累加位置？输出 tile 越大，同时保留的部分和越多；普通寄存器还要服务地址、控制和后处理。专用矩阵存储提供了另一种资源组织方式，同时要求程序显式处理其分配、访问与释放。

一条典型的结果路径可以按下面几个阶段理解：

```text
准备 TMEM 累加区域
  → 多个 K 块的矩阵乘加更新它
  → 等待需要的计算完成
  → 将后处理所需结果从 TMEM 读入寄存器，并满足读取完成条件
  → 做类型转换、bias 或激活，写出结果
  → 在所有使用完成后释放对应 TMEM 资源
```

TMEM 使用专门的访问指令和线程参与规则。先确定数据存放位置与生命周期，再到 [Blackwell 专题](./blackwell)中分析布局、容量和完整执行过程。[PTX 第五代 Tensor Core 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions)

取两个 K 块给某个输出贡献 −3 和 5，最终 ReLU 应为 2。TMEM 改变了部分和保存在哪里，没有改变“全部累加后才做 ReLU”的数学依赖。同样，已经发出最后一条 MMA，也不自动允许立刻读取或释放结果存储。

## 7. 从机制变化理解架构演进

| 设计变化 | 减少或改变的工作 | 新增或更显式的责任 |
|---|---|---|
| 全局到共享异步拷贝 | 普通寄存器中转，部分串行等待 | 拷贝完成、合作线程可见性、槽位复用 |
| TMA | 分散的地址计算和搬运发射 | 张量描述、事务完成、布局限制 |
| 异步矩阵执行 | 发起线程必须立即等待结果的限制 | 输入生存期与矩阵工作完成 |
| Cluster 与多播 | 部分重复供数和跨块交接 | 集群调度、目的存储与跨块同步 |
| SM100 TMEM | 矩阵结果的存储组织方式 | 专用资源的分配、读取与释放 |

现代 GPU 还在显存、缓存、GPU 间互连和资源隔离上演进。芯片内流水改善了一个 kernel 的工作方式；主机数据传输、多 GPU 通信和并发任务竞争则属于更大的系统范围。分析性能时，应先明确当前等待发生在哪个范围，再决定需要哪一类机制。

理解新架构不必从记指令名称开始。沿一块数据确认谁准备它、谁使用它、结果在哪里、哪个事件允许下一步，就能把新机制放回已经建立的 GPU 结构中。

## 阅读检查与后续方向

1. 输入 t0 已经搬入 S0，矩阵计算还没读完 S0。消费者可以开始计算吗？生产者可以用 t2 覆盖 S0 吗？
2. TMA barrier 已经确认输入到位，能否据此直接读取 WGMMA 的最终累加结果？还缺哪个阶段的保证？
3. SM100 的部分和位于 TMEM。后处理需要普通寄存器中的值，应该在时间顺序上安排哪些动作？

GPU 的前四篇至此覆盖总体执行、存储协作、矩阵计算与异步机制。接下来可以读 [Blackwell SM100](./blackwell)，详细追踪 TMEM 与矩阵执行，再读 [AMD CDNA](./cdna)作另一种架构对照。也可以比较 [NPU 的总体设计](../npu/architecture)，也可以在 [CUDA 异步流水实践](../../kernels/cuda/async_pipeline)中观察软件如何表达这些依赖。硬件机制与具体性能仍需结合目标设备验证。
