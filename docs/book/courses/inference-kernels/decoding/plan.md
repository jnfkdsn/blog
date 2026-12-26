---
description: 沿 0.5.2 的 FA2 批量前向推导查询打包、每段页数、工作项和每行局部结果的实际偏移。
keywords: FlashInfer、FA2、plan、merge_indptr、分页注意力、工作区
updated: 2026-12-26
pageClass: compact-tables
---

<script setup>
import PlanMap from './PlanMap.vue'
</script>

# 从 FlashInfer 的 plan 追到分页前向与合并网格

一条请求只带来一个新词元，按推理阶段叫解码。把它和另一条新增三行的请求放在一起，FlashInfer 却可以让两条请求都进入 `BatchPrefillWithPagedKVCacheWrapper`。这是因为这条接口允许每个请求带不同数量的查询。程序需要先知道如何切开这批工作，然后才能在每一层换上新的 Q、K、V 反复执行。

[FlashInfer 论文的算法 1](https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html)把不同长度的工作项排序，用优先队列把下一项交给预计负载较轻的 CTA。实际读库时，首先要确定调用进入哪条路径。本章固定 flashinfer-python 0.5.2，显式指定 `backend="fa2"`、NHD、BF16、因果前向、无窗口，键已经旋转。沿这条路径追下去，会看到一次按页数的二分查找。

## 计划入口需要的长度和头数

[Python 的 plan 入口](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/flashinfer/prefill.py#L1523-L1560)接收第 21 章的查询行边界、页表边界、物理页号、末页有效数。它还需要 16 个查询头、8 个键值头、宽度 128、每页 16 个位置。阶段内换一层权重，具体的键值改变，决定工作划分的这些量可以保持不动。

先跟踪新增行数为 1 和 3 的两条请求。每个键值头服务两个查询头，打包后有 2 和 6 行。非图模式按平均打包行数 4，在本机选择 [16 行查询块](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/utils.cuh#L303-L321)。两条请求各占一个查询块。若较长的请求需要多个查询块，每一块都可能要独立遍历它的键值段。

[计划器的这条分支](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L711-L725)以每 SM 两块为估算，在 24 个 SM 上给出 48 个主块的目标。每份请求工作都要由 8 个键值头各做一次，留给切分器的是 $48/8=6$ 项。这个 6 是代码选用的任务预算，既不等于线程块数，也不保证硬件恰好驻留这些块。

## 为什么每段恰好 49 页

设一段至多 $p$ 页。两个请求有 65 和 193 个页表项，所需任务数为

$$
F(p)=\lceil65/p\rceil+\lceil193/p\rceil.
$$

它对 $p$ 单调不增。自动选择在这组条件下找出能把工作压到六项内的最小页数。当前页宽下起点是 8 页，终点是 193。48 页时要 $2+5=7$ 项，49 页时只需 $2+4=6$ 项。于是每段上限为 $49\times16=784$ 个键。末段还要按真实长度截断。

<PlanMap />

有更多查询块时，[二分函数](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L101-L130)对每条请求的段数再乘它的查询块数。若不分段已有很多查询块，增大页数也无法把工作压进六项。代码可以走普通的非切分路径，预算并非任意批次都能满足的硬约束。

## 从六项工作还原十四份局部结果

[任务展开循环](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L577-L611)对请求、查询块、键值段依次编号。在本页的输入上，实测读回

```text
请求号          0  0  1  1  1  1
查询块号        0  0  0  0  0  0
请求内的段号    0  1  0  1  2  3
```

第一个请求的一行产生两份局部输出。第二个请求的三行，每行都有四份。因此对每个查询头而言，合并边界 `merge_indptr` 为 `[0,2,6,10,14]`。第 2 行就从第 6 份开始，取到第 10 份之前。每份有一个局部向量和一个 LSE。直接用[读者工程](../../../../../examples/inference-kernels/attention/read.py)执行 `python attention/read.py 1 3 49` 可以复算。

[设备采集](../../../../../examples/inference-kernels/attention/results/plan.json)中，主网格为 `[6,1,8]`，随后出现 `PersistentVariableLengthMergeStatesKernel`，网格为 `[72,1,1]`。后一个内核有自己的调度方式，不能用 72 反推有多少个逻辑片段。答案在合并边界里。

## 一条请求跨过两个查询块时

把 A 改成 9 行、B 改成 1 行，在普通模式下**固定**每段 49 页。若仍按前面的两项加四项，会漏算工作。打包后有 18 行和 2 行，平均 10 行，当前实现仍选 16 行高。A 要用两个查询块访问自己的两段，B 一个查询块访问四段。因此主工作项为 $2\times2+1\times4=8$。

合并结果却不按八项简单乘行数。A 的每个真实查询独立得到两份，B 的一行得到四份，每头共 $9\times2+4=22$ 份。[新增设备对照](../../../../../examples/inference-kernels/attention/results/blocks.json)的主网格为 `[8,1,8]`，读出的查询块号依次为 `0,0,1,1,0,0,0,0`，最后一个合并偏移为 22。用 `python attention/read.py 9 1 49` 可以检查相同推导。改变形状后要重新求查询块高度，它也由计划器选择。

## 合并网格为何从 72 块变为 168 块

合并内核处理的是一行的一个查询头。设最大查询总行数为 $R$，本机有 24 个 SM。[启动函数](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/cascade.cuh#L687-L712)用占用率接口估算此内核每 SM 至多能放 $C$ 块，启动量为

$$
24\min\{C,\lceil16R/24\rceil\}.
$$

4 行要合并 64 个行头组合，向上凑整到 72 块。10 行有 160 个组合，本机该内核的驻留上限足够，凑到 168 块。若输入大到触及驻留上限，[块号从自己的起点开始，按网格宽度步进](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/cascade.cuh#L386-L398)，一个块就可能依次负责多个组合。这里的驻留估算来自合并内核，不能搬用主计划器的每 SM 两块。
