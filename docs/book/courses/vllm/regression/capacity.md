---
description: 从固定 KV 容量切换到固定总预算，按 vLLM 的预热后显存测量与分层映射粒度推算 224 页和 160 页的来源。
keywords: vLLM、显存预算、可扩展 KV Cache、物理映射、内存碎片
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import MappedBudget from './MappedBudget.vue'
</script>

# CUDA Graph 占用的显存如何改变 KV 页数

图捕获前后可用于 KV 的预算相差 100 MiB。每页只要 1.75 MiB。按这个价格，少掉的空间大约相当于 57 页。实际页池从 224 页缩到了 160 页，少了 64 页。多出来的七页在哪里？

这里要区分两次取整。模型每次只能分配整页。底层的物理内存还要按另一种、更大的单位映射，并且本例有 28 组分别对齐的地址范围。

## 两种显存对照各自固定了什么

Qwen3-1.7B 有 28 层，每层 8 个 KV 头，每头 128 个分量。一个位置存下键和值，每个 BF16 两字节。每页 16 个位置，所以每层用 \(16\times8\times128\times2\times2\) 字节，正好 64 KiB。整页跨层 1.75 MiB。

[先前的对照](./matrix.md)显式指定 `kv_cache_memory_bytes` 为 512 MiB。[Worker](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu_worker.py#L767-L807)按这个值给缓存定容，本机未启用可扩展缓存。页数为 292，保留空页后 291 页可分配。不同路径都能放下同样的历史。捕获图另占的空间由整台设备承担，不能再把 512 MiB 当作模型进程的总上限。

第二种对照撤去显式 KV 限制，统一设置 `gpu_memory_utilization=0.47`。本机读到设备总量 8187.5 MiB，初始化时空闲 7034 MiB，请求预算为 3848.125 MiB。这里固定的是引擎据以规划的预算，驱动和其他进程仍可能改变实际空闲量。

## 为什么第一次估算还不能给出页数

[早期估算](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu_worker.py#L866-L891)在这次 [AE](../../../../../examples/vllm/results/regression/pressure-ae-total.json) 和 [AG](../../../../../examples/vllm/results/regression/pressure-ag-total.json) 中都给出约 480.84 MiB。此时打印的图估计值都是零。两组都启用了可扩展缓存，Worker 还会在[预热和捕获之后](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu_worker.py#L1339-L1364)按真实增长调整。只读到第一条日志就下结论，会误判成捕获没有代价。

先沿 AG 的[测量函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/extensible_kv_cache.py#L633-L659)算一次。下列数值均为 MiB。

1. 初始空闲 7034，预热后空闲 3520，已有 56 映射给 KV。由空闲差得到非 KV 占用 \(7034-3520-56=3458\)。这一步扣掉已经映射的 KV，避免让它挤占自己的预算。
2. 从请求预算出发，余量为 \(3848.125-3458\)，即 390.125。从物理空闲出发，算回已有映射，再留出安全空间。安全空间取 1024 和瞬时峰值的 75% 两者较大值，本例得到 \(3520+56-1024=2552\)。取两个余量中较小的一个。
3. 瞬时分配峰值约 57.94，PyTorch 保留区增长约 60。再扣两者的较大值，得到约 330.125。二者有重合，不能都扣。

AE 预热后空闲 3620，其他这些量相同，最后得到约 430.125。差值与 AG 捕获函数报告的 100 MiB 一致。两条路径还改变了编译方式，单凭差值不能把每个字节都归到特定的图池。[Guard](../../../../../examples/vllm/results/regression/pressure-guard-total.json) 的预算与 AG 相同。它只改变运行时是否重放，启动时仍然捕获那组规格。

## 每层再多一页时，一共要新映射多少

[可扩展缓存](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/extensible_kv_cache.py#L321-L336)记录了每段跨一页的步幅和映射粒度。本例有 28 段，每段的步幅 64 KiB，粒度 2 MiB，因而一个粒度正好覆盖 32 页。映射 \(b\) 页至少要

\[
56\left\lceil b/32\right\rceil\ \mathrm{MiB}.
\]

<MappedBudget />

160 页用 280 MiB，第 161 页一来，28 层各要多映射 2 MiB，总量跳到 336 MiB，已经超过 330.125。另一组能买到七个单位，即 392 MiB、224 页。若把所有层先相加再向上取整，就会错过这道台阶。换成层与页的排布不同的模型，应重新读段步幅，不能套用 32。

## 从分配器记录区分三种剩余空间

第一种是页池之外还能规划多少 KV，本例受映射粒度约束。第二种是页已经发给请求，尾部却还没写满。例如一条请求只写了 705 项，会占 45 页，最后 15 个空位通常不能分给另一个请求。第三种才属于 CUDA 分配器。它保留的空间里有可整体归还的段，也有被活跃分配夹住的空闲块。

在[另一次 AG 快照](../../../../../examples/vllm/results/regression/snapshot-ag.json)中，权重装载报告约 3292.30 MiB。处理这四条长提示前重置峰值，排空时仍分配 3313.05 MiB，期间已分配量的峰值 3313.94 MiB，保留 3426 MiB。差出的 112.95 MiB 里，[逐段统计](../../../../../examples/vllm/regression/snapshot.py)发现 26 MiB 来自完全空闲的段，约 86.95 MiB 位于仍有活动块的段。后者不能随整段释放，大小合适的后续申请仍可能使用。相比之下，[AE 快照](../../../../../examples/vllm/results/regression/snapshot-ae.json)的这两项分别是 4 和 73.92 MiB。

图捕获时的设备空闲差、分配器私有池和可扩展缓存的物理映射来自不同的统计口径。把 100 MiB 再加进 3426 MiB 会有重复计算的风险。这次快照也没有分配重试或显存耗尽的记录。后面调度器拿不到 KV 页时，检查的是池内的可用页数。

另有两次[没能完成启动的探测](../../../../../examples/vllm/results/regression/startup-failures.json)。当时比例设为 0.62，早期采样的总消耗已经超过请求预算，规划阶段就报没有可用缓存。即时路径同样失败。记录没有给出某次 CUDA 分配失败的块大小，也无法确定多出的占用来自哪里。不能据此指认图捕获或内存碎片，更不能把它们当成两条成功运行的零吞吐样本。

现在已有了两种实际页数。它们影响哪一条请求，取决于调度器[先检查整段提示还是只看本轮分块](./pressure.md)。
