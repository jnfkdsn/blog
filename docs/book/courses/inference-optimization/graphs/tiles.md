---
description: 从任务数约束推导分页分片宽度，解释固定启动网格怎样处理不同长度的注意力任务。
keywords: Split-KV、任务调度、FlashInfer、FA2、GQA、二分搜索、有效位、block_valid_mask
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import ChunkChoice from './ChunkChoice.vue'
</script>

# 从 GPU 任务上限推导 KV 分片大小

如果让一个线程块顺着一条长历史一直算到底，短历史的线程块可能早就结束了。[第 10 章的 Split-KV](../partition/splitkv.md)展示了一种选择分片数的方法。现在换到 FlashInfer 0.5.2 的分页预填充实现。这里同一批有好几种历史长度。调度器给它们选一个共同的**每片页数**，再由各自的长度算出需要多少片。

先把“任务”说清楚。固定一个 KV 头后，一个任务负责某个请求的一块查询与一段键值的组合。它产生这一段的局部注意力结果。多个任务可以共同服务一行查询，最后还需要一次合并。

## 一个查询块能覆盖几行

实验有 16 个查询头与 8 个 KV 头。每个 KV 头服务两个查询头。把同一位置上共享键值的两个查询头沿行堆放，一个请求的 $q_i$ 行就变成 $2q_i$ 个计算行。这样做允许它们共同使用加载进来的键和值。

在[这条 FA2 路径](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L527-L555)中，为了让设备图能覆盖多种行分配，初次计划需要给查询块选择一个固定宽度。设两个请求都非空，四行最多有三行属于一个请求。乘以分组大小 2 后，单请求最多占六个计算行。[选择函数](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/utils.cuh#L303-L317)有一个针对计算能力主版本至少为 8 的分支。本机为 8.9，六个计算行没有超过 16，因而选出 16 的查询块宽度。于是无论按 1+3 还是 3+1 分配，每个请求都只需要一个查询块。

更一般地，$b$ 个请求占 $Q$ 行，分组大小为 $g$，每块宽度为 $T$。分开取整后，总块数满足

$$
\sum_i\left\lceil\frac{gq_i}{T}\right\rceil
\le \left\lceil\frac{gQ}{T}\right\rceil+b-1.
$$

合并两个实数再向上取整，比分开取整至多少 1。反复合并 $b-1$ 次就得到上界。这里右边等于 2。如果把请求边界抹去，只用 $\lceil8/16\rceil=1$，会少留一块，因为这个实现不把两个请求塞进同一个查询块。

## 为什么上限恰好是六

本次 GPU 有 24 个 SM。[规划代码](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L710-L733)用每个 SM 两个块估计分片时的目标网格。除以 8 个 KV 头，每头可分配的任务目标为

$$
M=\left\lfloor\frac{24\times2}{8}\right\rfloor=6.
$$

这是这份实现的选择。它没有测出本次内核实际同时驻留了几个块。源码在图模式下还会取这个目标与查询块数上界的较大者，给启动网格留出位置。即使不切历史，查询本身也必须放得下。

页宽是 16。两份长度分别需要 65 页和 193 页，最后一页各只有一个有效位置。设每片最多 $c$ 页。当前没有窗口限制，两个请求都只有一个查询块，任务数就简化成

$$
N(c)=\left\lceil65/c\right\rceil+\left\lceil193/c\right\rceil.
$$

切得细有利于分工，也增加了待合并的局部结果。这条路径在满足任务上限的宽度里找最小值。宽度每增加一页，各项只会持平或下降，因此[二分搜索](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L101-L131)可以舍去整段不可能的答案。搜索下界在本例是 $128/16=8$ 页。试 $48$ 页需要 $2+5$ 个任务。到 $49$ 页，长历史的最后一页终于能放进第四片，变成 $2+4$。这两个相邻值已经足以证明最小可行宽度。

<ChunkChoice />

每片 49 页等于 784 个位置。这是片的跨度，末片实际能读多少仍由页数、末页长度和因果边界决定。若换成含多个查询块的请求，每个请求的片数还要乘上它的查询块数。不能把上面的两项简式直接套到长预填充。

## 固定六个位置，只用其中五个

把历史缩到 129 和 257，分别为 9 和 17 页。从搜索下界 8 开始，$2+3=5$ 个任务已经够用。规划器仍然为每个头保留六个任务位置，写入的有效位变成 `[1,1,1,1,1,0]`。若两份历史都只有 17 个位置，就只用前两个任务。

这三种长度的[实际设备记录](../../../../../examples/inference-optimization/results/graphs/schedule.json)里，第一个内核的网格都是 `[6,1,8]`。横向六个位置，另一维八个 KV 头，共 48 个块。有效位让多出来的位置不承担有效分片。合并内核另起一个 `[72,1,1]` 网格，不应拿它的块数去数分片。

两份历史都只有 17 个位置时，每行只剩一片，数学上已经无需把多份结果合成一份。为何还看得到合并内核？注意[搜索函数的返回值](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L119-L130)。在默认自动分片路径上，只要启用图模式，即使一片就够，`split_kv` 也会为真。于是[调用代码](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/csrc/batch_prefill.cu#L291-L318)仍提供临时向量地址，[执行分支](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L2635-L2662)仍将局部结果交给 `VariableLengthMergeStates`。固定两步的程序可以处理每行不同的份数，包括一份。

还可以反过来试。把长历史的片宽强制设成 16 页，需要 $5+13=18$ 个任务。当前只留了六个位置，安装版在[建表时拒绝](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L588-L615)了这个选项。实验到此停止，不拿更新未完成的工作区继续执行。

如果总任务数和每一片的起点都没变，计划还要不要更新？回到 A 和 B。它们的分片确实完全相同，区别藏在下一步的合并里。
