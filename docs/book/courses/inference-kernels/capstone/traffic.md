---
description: 在三个历史长度下同时核对线程块、张量指令和存储层次，辨认拆分究竟节省了什么。
keywords: Nsight Compute、L2、DRAM、sector、计数器
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import TrafficLayers from './TrafficLayers.vue'
</script>

# 用硬件计数区分逻辑读取、L2 请求与显存流量

上一节给 3073 加五条 33 的负载算出了 12.65 MiB 有效键值。实际读了多少？答案可能是 13.21 MiB，也可能是 1.99 MiB。两个数来自同一次采集，分别在不同接口上计数。

## 先核对计数覆盖了哪些内核

[采集程序](../../../../../examples/inference-kernels/capstone/hardware.py)在 RTX 4060 Laptop 上为两种计划分别准备查询和分页缓存。计划在范围外建立。先跑 32 次，再围住同一条流的 8 次普通调用。用 Nsight Compute 的应用范围重放（`app-range`），保持设备原有的时钟和缓存管理。每份范围合计除以 8，得到一次调用的平均数。这里没有在每次调用前人工清空缓存。

默认计划每次计到 48 个线程块。拆分后计到 **184** 个。主计算是 88 个，为什么还多出 96 个？6 行乘 16 个查询头有 96 份最终结果。[这版合并内核](../decoding/plan.md)在本机为它们另启一个 96 块的网格。只采名字里含 `BatchPrefill` 的内核，就会把这部分漏掉。

各项计数可以从[原始汇总](../../../../../examples/inference-kernels/capstone/results/traffic.json)复算。以 3073 长度的默认版为例，

| 计数 | 范围合计 | 折成每次调用 |
|---|---:|---:|
| 全局加载在 L1TEX 处的扇区 | 3,399,936 | 12.97 MiB |
| L2 读扇区 | 3,462,339 | 13.21 MiB |
| 显存读取字节 | 16,655,744 | 1.99 MiB |
| 显存写入字节 | 5,089,152 | 0.61 MiB |

前两行的单位都是 32 字节扇区。比如第二行要乘 32，再除以 8 和 $2^{20}$。后两行的单位已经是字节。一个请求可以覆盖多个扇区，L2 还可能服务其他来源的请求。不能把 L2 读和全局加载计数之差解释为某个队列的未命中数。[Nsight Compute 的指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)区分了计数来源、操作和汇总方式。

## 同一条历史重复读，显存只承担部分流量

<TrafficLayers />

3073 组拆开以后，L2 读量从 13.21 增至 13.55 MiB。张量管线指令数也从每次 57,024 增到 60,192。这已经能排除“少读了很多历史”或“张量指令更少”两种简单解释。多出来的 3168 条指令还可以从程序里算出来。

[单独计时](../../../../../examples/inference-kernels/capstone/results/rates.json)时不挂分析器，对准备好的固定输入连续重放。3073 组从 92.65 降到 30.12 微秒。工作总量相近，最长的一段缩短，更多块有机会同时推进。这和前面关于任务长尾的解释相符。

## 为什么多执行了 3168 条矩阵指令

先找循环每次处理多少个位置。当前查询块高为 16。[FA2 的线程分工](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L55-L73)让四个线程束分担 KV 方向。每束一次至少取 16 个位置，能否一次取更多，取决于[寄存器与共享内存预算](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L2580-L2607)。

本机每个 SM 有 102400 字节共享内存。按这段代码希望容纳两个块的估算，每块预算 51200 字节。Q 占 $16\times128\times2=4096$ 字节。四束各加 16 个位置，要为 K、V 各存 $128\times16\times4$ 个 BF16 数，合计增加 32768 字节。剩余空间只能放一份，所以每轮推进 64 个位置。这里推导的是选型依据，实际驻留还可能受其他资源限制。

再数循环次数。单行因果解码能看完整段，[每段分别向上取整](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L2215-L2223)。默认版每个键值头要做 $\lceil3073/64\rceil+5=54$ 轮。按 33 页切分，长历史变成五段 528 和一段 433，每头要做 $5\times9+7+5=57$ 轮。分段会给每一段各留一块尾部，不能先把所有有效长度加起来再取整。

每轮每个线程束又执行几条矩阵指令？本机[对应的 SM89 特化](../../../../../examples/inference-kernels/capstone/results/loops.txt)里，回跳到 `0x19a0` 的循环有 33 条 `HMMA.16816.F32.BF16`。

- QK 计算一块 $16\times16$ 分数，归约维为 128。每条覆盖 $16\times8$ 个输出、归约 16 项，所以需要 $2\times8=16$ 条。
- 概率块乘 V，输出 $16\times128$，这次归约维只有 16，仍要 16 条。
- 还有一条用在[分母的行和](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L975-L985)。[实现](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/mma.cuh#L538-L550)把一侧操作数填成 1，用矩阵乘加求和。

因此每多一轮，全体 8 个头、每块 4 束合计增加 $8\times4\times33=1056$ 条。三轮正好多 3168 条。把 54 或 57 乘上 1056，也恰好得到上面两个总数。6145 那组同样可以从 102 轮和 105 轮复算。这里用静态反汇编和动态总数交叉核对，没有按每个程序计数器地址采样。

## 当一轮需要接近 49 MiB 键值

把最长历史改成 12289，五条短请求不变。有效键值增至约 48.65 MiB。默认、拆分两种计划的显存读量分别约 50.04、49.91 MiB，已经和一轮的逻辑读取同量级。虽然还在反复用相同的地址，也不能再假设下一轮都能从片上取得。热态计时从 387.57 到 362.18 微秒，只节省约 6.6%。

这给出了两个不同的设备改进方向。短历史可以先检查能否缩短每块的串行工作，长历史则值得估计提高显存吞吐能节约多少时间。中间的 6145 组会给这种估计制造一个麻烦。计数和计时来自两种不同的调用方式，能否把它们直接放到一个式子里？
