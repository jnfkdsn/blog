---
order: 6
title: AMD CDNA：Chiplet、Wavefront 与矩阵数据通路
updated: 2026-11-24
---

# AMD CDNA：Chiplet、Wavefront 与矩阵数据通路

理解另一家 GPU，最有用的办法是重新回答已经熟悉的问题：一组线程在哪里执行，它们的输入怎样进入计算单元，部分和放在哪里，什么时候能够继续使用结果。AMD CDNA 仍然是面向大量并行工作的 GPU 架构，但程序分组、标量与向量执行、片上共享存储和封装组织都有自己的设计。

本章以 **CDNA 3 的 MI300X/MI325X 与 CDNA 4 的 MI350X/MI355X** 为参照。前半章从封装进入一个 Compute Unit（CU），后半章沿一个矩阵块理解 LDS、MFMA 与同步，再讨论代际变化为什么会影响同一份算法的调度。

这些产品属于 AMD Instinct 计算加速器系列，采用 CDNA 计算架构。Radeon RX 和 Ryzen NPU 属于其他产品及架构路线。查阅代码时，可以通过产品型号、架构代际和编译目标三个名称定位具体设备。[AMD GPU 架构文档入口](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)

## 1. 从封装到计算单元

<div class="source-figure">

![AMD MI350X 和 MI355X 的八个 XCD、两个 IOD、HBM 与互连关系](./images/cdna4-package.png)

</div>

图源：[AMD ROCm：MI350 系列微架构](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html)。八 XCD 配置对应本章的 MI350X/MI355X。

先看上方重复出现的 **XCD**：它们集中放置计算单元与较近的缓存。再看承担连接的 **IOD**：它们组织内存控制器、memory-side cache 和互连；这张概念图合并展示了相关通路，没有按两个 IOD 画出物理边界。HBM 位于计算芯片外，通过这些存储通路向计算部分提供数据。

Chiplet 将职责拆到不同晶粒，便于分别选择制造和扩展方式，同时引入跨晶粒访问。HBM 分区、经过的 IOD 和传输路径都会影响延迟与带宽，这些物理差异也会影响统一设备内的执行成本。

再放大一个 XCD：

<div class="source-figure">

![AMD CDNA4 XCD 内部的调度器、CU、L1 与共享 L2](./images/cdna4-xcd.png)

</div>

图源同上。该图用 CU0 到 CU35 表示计算单元，并画出调度、队列与共享 L2。文档说明物理设计按四组、每组九个 CU 组织；MI350X/MI355X 每个 XCD 启用 32 个，八个 XCD 共 256 个。图上的物理单元数量与具体产品启用数量要分开读。

沿图追踪一次访存：执行 kernel 的 CU 发出请求，近处缓存命中时可以较早返回；未命中时继续沿 XCD、IOD 的存储通路访问数据。反过来，片上计算再多，如果许多 CU 同时等待同一级存储，增加可发射工作也不能突破那一级的供数能力。

## 2. Workgroup、Wavefront 与 CU

HIP 的 work-item 可以先理解为一个程序线程，workgroup 是需要共同使用 LDS 和组内同步的一组线程。一个 workgroup 的 wavefront 被安排在同一个 CU 上。本文涉及的 CDNA 目标使用 **64 个 work-item 的 wavefront**；它与 NVIDIA 常见的 32 线程 warp 在分组宽度上不同。[HIP 硬件实现](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html)

例如一个 256 线程 workgroup 分成四个 wavefront。若各 wavefront 都参与搬运某个矩阵块，只有其中一个 wavefront 已完成，不能说明整个块已经就绪。需要覆盖所有生产者与消费者的同步关系。

wavefront 是共同执行指令的逻辑线程组。某条指令需要多少周期，取决于该代际的执行宽度、吞吐与延迟。

CU 内部又区分几类工作：

| 工作 | 主要涉及的状态或单元 | 例子 |
|---|---|---|
| wavefront 内一致的控制与计算 | 标量指令、SGPR、SALU | 对所有 lane 相同的循环控制与部分地址信息 |
| 每个 work-item 各自的数据计算 | 向量指令、VGPR、VALU | 每个 lane 的元素、索引与后处理 |
| 组内显式数据交换 | LDS 及相应指令 | 合作准备矩阵输入块 |
| 矩阵乘加 | MFMA 矩阵执行管线 | 多个 lane 共同持有矩阵片段并更新结果 |

Scalar 路径处理 wavefront 内一致的计算。编译器证明某项计算对整组线程相同后，可以利用它；各 lane 不同的数据则使用向量状态。[ROCm Compute Profiler：CU 结构](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.0/conceptual/cdna/compute-unit.html)

## 3. 一块矩阵数据怎样进入 MFMA

选择常见的合作分块方案：workgroup 负责一个输出块，沿 K 分轮；线程先从全局存储取得 A、B 的一部分，整理到 LDS，再按矩阵指令所需的片段读出。MFMA 使用各 lane 持有的输入片段，更新相应的累加寄存器状态。

![CDNA 的合作搬运、LDS 读取与矩阵计算路径](./images/cdna-matrix-path.svg)

图展示教学选择的一条路径。某些目标和指令支持更直接的 global-to-LDS 搬运，具体实现也可以省略部分中转；是否可用应查目标 ISA，不能把这幅图理解为所有 MFMA 内核唯一的装载序列。

LDS 的作用不只是“比 HBM 快”。合作搬入的数据可以被多个消费者重新组合读取：全局访问先按连续地址组织，矩阵指令消费时再按片段布局取得输入。这样，同一份数据可以服务多个输出，线程从 HBM 取得数据的分工也不必等于执行矩阵乘法时持有数据的分工。

MFMA 的结果同样有 lane 到矩阵元素的对应关系。一个寄存器变量未必就是整块矩阵，也不能把 lane 编号直接当作输出行号。精确映射要按指令形状、数据类型和架构查看。AMD 提供的 [Matrix Instruction Calculator](https://github.com/ROCm/amd_matrix_instruction_calculator)可用于观察这种分布；这里首先建立的是“多线程各持有片段，共同完成矩阵工作”的模型。

CDNA 的累加状态可能使用 VGPR、AGPR 等寄存器，具体形式由代际和 MFMA 指令规定。与 SM100 的 TMEM 比较时，可以分别查看部分和的存放位置、访问指令、资源管理和线程分布。

## 4. LDS 容量、Bank 与同步

现在给上述路径加上具体资源。采用 FP16 输入，输出块 `BM=64、BN=64`，每轮 `BK=32`：

```text
A 块：64×32×2 = 4096 字节
B 块：32×64×2 = 4096 字节
一对输入：8 KiB
两套输入槽：16 KiB
```

这还没有包括布局 padding、其他共享数据和累加寄存器。双槽允许下一轮准备与当前轮计算重叠，但要分别等待“新数据可以读”和“旧数据不再使用”。

`s_waitcnt` 等机制等待本 wavefront 的在途操作；组内 barrier 协调各 wavefront 会合。一个 wavefront 写 LDS、另一个读取时，需要同时建立完成、可见性和执行顺序。[AMD CDNA4 ISA](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf)

LDS 还按 bank 组织。CDNA3 的 64 KiB、32 bank 与 CDNA4 的 160 KiB、64 bank 是实际代际差异。用 CDNA4 的简单 32-bit word 模型观察：

```text
bank = word_index mod 64
连续 word 0..63 → 覆盖 64 个 bank
word 0,64,128,... → 落入同一个 bank 的不同地址
```

这个模型展示跨步访问为何排队。具体宽指令的服务批次还依赖其访问方式；padding 和 swizzle 可调整 bank 分布，同时需要保持逻辑元素对应。

更大的 LDS 可以容纳更深的流水或更大的输入块，但还要考虑寄存器和驻留限制。若一个 workgroup 使用过多 LDS，其他工作可用的空间就会减少；若寄存器已成为瓶颈，单独增加 LDS 也难以提高并发。

## 5. 从 CDNA3 到 CDNA4 的实际变化

| 观察层次 | CDNA3：MI300X/MI325X | CDNA4：MI350X/MI355X | 为什么影响执行 |
|---|---|---|---|
| 编译目标 | `gfx942` | `gfx950` | 指令、类型与资源条件按目标生成 |
| 本章产品的封装 | 八 XCD、四 IOD | 八 XCD、两 IOD | 晶粒与内存通路的组织不同 |
| 每 CU 的 LDS | 64 KiB、32 bank | 160 KiB、64 bank | 块容量与 bank 布局需要重新评估 |
| 低精度矩阵能力 | 支持相应 FP8 等形式 | 增加 MX 块缩放等形式 | 数值、尺度及输入布局需要一起准备 |

封装与资源依据：[MI300 微架构](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html)、[CDNA4 白皮书](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)。这里选择两代具体产品作比较，没有把整个 Instinct 系列归为同一组配置。

LDS 容量增加后，原先放不下的调度可能成为候选；bank 组织变化后，原布局要重新检查。块缩放还需将尺度与数值按指令要求一起搬运。

还有一种容易遗漏的变化是数据格式本身。相近的 FP8 名称可能采用不同编码与特殊值规则。迁移旧权重或内核时，需要确认数据如何编码、转换及解释；这属于正确性条件，不能等性能测试不达标时才检查。

## 6. Chiplet、分区与多 GPU 的边界

硬件和驱动可以按不同模式暴露 XCD 的计算与内存分区。性能分析前，应先确认当前模式中的设备可见范围和内存归属。

MI350X/MI355X 的官方文档给出了按 XCD 划分计算资源、按 IOD 组织内存分区的配置。选择更局部的内存访问，可能减少跨 IOD 流量；把任务切得过小，又可能失去负载均衡与资源共享机会。分区应服务于具体任务的隔离、容量与局部性要求。

再向外一层，GPU 间 Infinity Fabric 连接不同加速器，HBM 通路连接设备存储，LDS 服务 CU 内的 workgroup。名字都涉及“高速连接”，用途却不同。一次多 GPU 矩阵计算既可能受本地 MFMA 供数限制，也可能受跨设备分片交换限制，应先确认等待发生在哪一层。

理解到这里，阅读 AMD 内核时就可以把长代码拆成几项明确工作：选择输出块，分配 LDS，安排合作搬运，按 MFMA 布局读取，持续累加，等待完成并写回。实现细节仍需查阅，但已经知道每项细节在解决什么问题。

## 阅读检查与衔接

1. 本章 256 线程 workgroup 有多少个 wavefront？确认整个 LDS 输入块就绪，需要等待哪些生产者？
2. FP16 输入、`BM=BN=64、BK=32` 时，两套 A/B 输入槽共多少空间？这个数是否包括 C 的累加状态？
3. 从 CDNA3 迁移到 CDNA4，LDS 变大且 bank 数变化。为什么“旧布局仍合法”“旧布局仍高效”需要分别检查？

GPU 部分到这里已经能用两家设计比较线程执行与矩阵数据通路。进入 [NPU 总体架构](../npu/architecture)后，再看以显式缓冲、阵列和专门执行控制组织工作的不同选择。
