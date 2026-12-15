---
order: 5
title: 昇腾 A2/A3：分离计算、存储交接与系统互连
updated: 2026-11-24
---

# 昇腾 A2/A3：分离计算、存储交接与系统互连

昇腾架构里最需要先建立的关系，是矩阵计算、向量计算与数据搬运怎样分工。知道 Cube 擅长矩阵乘法、Vector 处理逐元素运算，还不足以解释一个融合算子：矩阵结果先放在哪里，向量核怎样取得它，什么时候可以复用临时空间，都会影响正确性和性能。

本章采用官方文档明确列出的 **Atlas A2/A3 训练系列与相应推理系列的分离架构**。先沿一个 `Y = gelu(A @ B)` 建立核内与核间的数据路径，再区分 A2/A3 的共同计算模型、A3 的双 Die 组织以及服务器互连。带有 A2 名称的其他产品不一定采用这里的编程模式，型号范围必须以文档为准。

## 1. AIC、AIV 与独立控制

<div class="source-figure">

![昇腾 NPU 架构 2201 的 AIC AIV 分离结构与数据通路](./images/ascend-2201.png)

</div>

图源：[Ascend C：NPU 架构版本 2201](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)。图描述该 IP 配置的核内结构；产品的芯片数量与服务器拓扑不在图内。

先看上半部分 AIC。Cube 进行矩阵计算，L0A、L0B 提供左右矩阵，L0C 保存矩阵结果与部分和。输入准备还涉及 L1 和搬运单元，结果经 FixPipe 等通路输出。

下半部分 AIV 的 Vector 从 UB 取得输入并保存结果。AIC 和 AIV 各自具有 Scalar，可以分别执行控制和地址相关工作，再通过同步协调数据交接。

CANN 将这些产品归入分离模式，以一个 Cube Core 和若干 Vector Core 的组合作为相应 AI Core 的计数概念；2201 配置文档给出 AIC:AIV 为 1:2。阅读“核数”时应确认计数对象，程序则通过平台信息取得实际配置。[CANN 8.3 RC1 基本架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)

独立控制带来重叠机会：AIC 计算下一块时，AIV 可以处理上一块。但也意味着程序需要显式协调它们的数据依赖。AIV 不会因为“程序中写在 matmul 后面”就自动知道另一个核的结果已经可读。

## 2. 存储分工与块容量

理解存储时，先回答谁使用它，再看容量：

| 位置 | 在本章路径中保存什么 | 主要关联的工作 |
|---|---|---|
| GM | 输入、输出与跨核交接块 | 全局数据与各核间交换 |
| L1 | 准备供 Cube 使用的输入块 | 复用、格式准备与下一层供数 |
| L0A / L0B | Cube 当前使用的左右矩阵 | 矩阵乘加输入 |
| L0C | 同一输出块的部分和 | 跨 K 块累加与结果输出 |
| UB | AIV 的输入、输出及向量中间值 | Vector 运算与搬运流水 |

数据需要沿硬件支持的连接交接。例如 L0C 结果要按相应通路转移后再供 AIV 使用；L1 的输入格式与范围也由软件显式安排。

2201 文档列出的物理容量为 L1 512 KiB、L0A/L0B 各 64 KiB、L0C 128 KiB、UB 192 KiB。实际分配应使用平台接口和编译配置给出的可用量，扣除框架与 API 所需保留空间。[2201 存储规格](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)

取 FP16 输入、FP32 累加，逻辑块为 `BM=BN=128、BK=64`：

```text
A 块：128×64×2 = 16 KiB
B 块：64×128×2 = 16 KiB
C 部分和：128×128×4 = 64 KiB
```

一对输入总共 32 KiB，但它们分别占用 L0A 与 L0B。两个 C 块则在逻辑上已经需要 128 KiB，达到上述 L0C 总容量。是否能采用这种安排，还要检查布局、对齐、指令与资源约束。这说明容量预算要按存储类别分别计算，不能把所有片上 SRAM 相加后统一支配。

## 3. 格式转换也是供数的一部分

上面的公式按数学矩阵计算大小，Cube 实际消费的数据还需满足分形布局等要求。一个 ND 形式的矩阵块，可能需要在搬运过程中整理为后续存储和矩阵单元期望的布局。

2201 文档为 L0A、L0B、L0C 分别推荐 ZZ、ZN、NZ 等分形组织。这些格式规定元素在存储中的分组和排列，分别适配 A、B 及累加结果的读取方式。

这与 GPU 中先合作搬入 shared memory、再按矩阵片段读取有共同问题：全局连续访问、片上复用和计算单元的输入排列，需要一起安排。但实际布局与搬运能力由各自硬件定义，不能把 GPU 的 swizzle 公式直接套进 L0A。

尾块要同时满足输入搬运、填充、有效元素计算和输出写回条件，各阶段都需要保护实际访问范围。

## 4. Matmul 到 GELU 的完整交接

现在沿第一张图选择一条具体实现路径。它是教学方案，不宣称复述某个库的唯一实现。

AIC 先按 K 分轮准备 A、B，送到 L0A、L0B；Cube 持续更新同一份 L0C 部分和。只有完整 K 归约完成，这个输出块才可以进入最终 GELU。随后 FixPipe 按所需格式和精度把结果写到约定的 GM 临时区域。

AIV 等待该块写好且满足可见性条件，再将它从 GM 搬入 UB。Vector 完成 GELU 所需的运算，最后把结果写入输出。若 AIC 与两个 AIV 协作，可以按约定将输出块分成互不重叠的部分交给两个 AIV；具体分配仍要与块编号、有效范围和同步对应。

![教学选择的 AIC 到 GM 再到 AIV 的矩阵结果交接](./images/a2-matmul-activation.svg)

这幅图抽取了官方结构中的相关通路，适用于本章选择的 A2/A3 分离路径。GM 临时结果在两个核之间交接，UB 是 AIV 自己处理该结果的本地空间，两者的生命周期不同。

Matmul 与 GELU 融合后，仍按硬件通路交接数据，所选方案可能继续经过 GM。其收益可来自任务组织、跨块流水或其他中间数据的消除。

FixPipe 支持特定类型、布局转换及部分激活。选择 GELU 后处理路径时，需要核对具体功能、精度和接口，再决定能否省去独立向量步骤。

## 5. 两套空间与两个完成方向

设 AIC 与 AIV 通过 GM 槽 G0 交接块 0，AIV 使用自己的 UB 槽 U0 处理它。整个过程有两个重要时刻：

- G0 的写入完成并可见，AIV 才能开始安全读取它。
- AIV 已完成从 G0 到 U0 的最后一次读取，且没有其他消费者，G0 才可以被下一块覆盖。

第二个时刻可能早于 GELU 完成。数据已经完整到达 U0 后，Vector 可以继续使用 U0，AIC 同时复用 G0。此时仍不能覆盖的是 U0 中正在计算的数据。

![GM 交接槽与 UB 工作槽的不同生命周期](./images/ascend-slot-lifetime.svg)

图按依赖顺序排列事件。G0 和 U0 分别在最后一次使用结束后释放：精确跟踪两者能创造更多重叠机会，也能避免数据过早被覆盖。

同步还需要分范围。核内的搬运流水与 Vector/Cube 之间有事件依赖；AIC 与 AIV 之间使用相应的核间同步协议；不同设备的数据交接又涉及通信与可见性。`CrossCoreSetFlag`/`CrossCoreWaitFlag` 一类接口为相应核间模式提供控制，但具体 mode、参与核与事件管理必须与实现匹配。[CANN 核间同步接口](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/ascendcopapi/atlasascendc_api_07_0206.html)

一个 128×128 FP32 结果若沿行分给两个 AIV，每个处理 64×128，即 32 KiB。每个 AIV 为输入准备两个槽就需要 64 KiB UB，还要为 GELU 中间值和输出留出空间。划分工作时，需要同时计算这部分资源开销。

## 6. A2 与 A3 应比较哪些层次

A2 与 A3 的比较先分层，才能判断某个变化是否影响当前 kernel：

| 层次 | A2/A3 共同认识 | A3 需要进一步关注的内容 |
|---|---|---|
| 本章选定的核内编程架构 | AIC/AIV 分离，分别使用对应计算和本地存储 | 仍按具体 IP 配置与 API 支持表确认功能 |
| 核间数据交接 | 本章矩阵到向量路径通过 GM | 双 Die 场景还需确认数据与参与核的归属 |
| 封装内互连 | 按数据实际分配与执行位置追踪路径 | 官方工具提供 SIO 的 Die 间带宽观测 |
| 设备与服务器 | 型号决定容量、核数与互连配置 | A3 服务器/超节点提供更大范围的互连组织 |

这里有两个可直接核验的 A3 特征。第一，CANN 的相应通信算子说明明确指出 A3 场景下单卡包含双 Die，并且某些参数中的“本卡”按单 Die 解释。第二，性能工具将 A3 的 SIO 数据作为 Die 间传输观测，区分 die 0 与 die 1；对 A2 相应 SIO 数据则标为不具有参考意义。[A3 通信接口的 Die 口径](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/aolapi/context/ops-transformer/aclnnMoeDistributeDispatchTeardown.md)、[CANN SIO 分析](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/devaids/Profiling/atlasprofiling_16_0059.html)

这意味着“同一张卡”“同一逻辑 rank”“同一个 Die”不一定是同一个划分。读通信算法时，如果某个字段说本地 token 数，必须先确认本地的范围。否则可能把跨 Die 工作当作核内操作，甚至错误估算缓冲和发送量。

是否经过 SIO，取决于计算位于哪个 Die、数据如何分配以及算子的执行安排。分析时可以先追踪核内的数据交接，再查看哪些访问需要跨 Die。

## 7. 从设备到超节点

Atlas 800I A3 的产品资料列出了单服务器八颗昇腾处理器，以及多机组成最大 384 NPU 高速互联系统的配置。[官方产品资料](https://e.huawei.com/cn/products/computing/ascend/atlas-800i-a3)描述的是服务器与系统层次。

![AI Core、Die 间与设备间三个不同的数据交换范围](./images/ascend-scopes.svg)

图按通信范围组织这些机制：核内有 AIC/AIV 交接，Die 间可以经过 SIO，设备间使用 HCCS 等通路。即使地址统一描述，不同位置的数据仍需经过相应路径，因此成本取决于数据实际存放在哪里。

以模型并行的矩阵计算为例，如果不同设备各自产生完整输出的不同部分，后面可能需要交换或拼接这些部分；如果沿归约维切分，得到的是同一输出的多个部分和，就要通信合并。只有合并后的结果才可以进入依赖完整值的激活或归一化。

更强的系统互连降低分片通信成本，核内供数、矩阵计算与格式转换仍需各自优化。若小算子的瓶颈位于 UB 或 Vector，就优先检查对应阶段。

分析 A3 上的性能时，可以先沿三层收集证据：核内单元是否等待，选定 Die 之间是否产生明显传输，再看跨设备通信是否阻塞模型推进。这样既不会把所有问题归结为 Cube 利用率，也不会在没有通信瓶颈时先重写分布式算法。

## 阅读检查与衔接

1. 本章逻辑块 `BM=BN=128、BK=64`，FP16 输入、FP32 累加。A、B、C 各需多少字节，分别约束哪类本地存储？
2. AIV 已将 G0 的全部数据搬进 U0，Vector 仍在计算，且 G0 没有其他消费者。G0 与 U0 哪个可能先被复用？依据是什么？
3. A3 通信接口中“本卡”按单 Die 解释，为什么不能直接把服务器的 NPU 数当作该接口的所有计数口径？需要核对哪些边界？

继续学习 [Ascend C](../../kernels/ascend-c/)时，可以把队列、缓冲、事件和矩阵接口放回这些具体职责。阅读 [AscendNPU-IR 的冗余搬运案例](../../compile/npu-ir/insert_slice_transfer)时，则可以进一步区分 IR 中的张量更新、编译器插入的搬运与最终设备存储访问。
