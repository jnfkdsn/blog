---
description: 用同一组批次变化比较 v0.11.2 的持久批次压实和 v0.36.0 的状态索引，追踪移行所涉及的数组。
keywords: GPUModelRunner、persistent batch、InputBatch、condense、swap_states、idx_mapping
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Holes from './Holes.vue'
</script>

# 两代 GPU Model Runner 怎样更新批次与复用空位

设 A、B、C 同时在执行。下一轮 A 结束，只剩 B 和 C。设备计算只需要紧凑的两段输入，但 A 留下的空位该怎么处理？

vLLM 的两代 GPU Model Runner 对“哪张表应当紧凑”作了不同选择。这也解释了为什么沿着前课的 `input_batch.req_id_to_index` 寻找当前请求状态，会在新版源码中找错位置。两次讨论的引擎都叫 V1。这里比较的是引擎内部执行模型的两代实现。

## 持久批次怎样从尾部补空位

在 v0.11.2 的 [`_update_states`](https://github.com/vllm-project/vllm/blob/275de34170654274616082721348b7edd9741d32/vllm/v1/worker/gpu_model_runner.py#L671-L714) 中，一条请求可以有一份独立的缓存状态，同时占据持久输入批次的一行。连续两次调度高度重合时，留下来的行能沿用许多信息。一次更新先处理结束和本轮没有排上的请求。暂时没有排上时，可以保留批次外的请求状态。

假设原表从低到高是 A、B、C。这轮没有新请求填空，于是 [condense](https://github.com/vllm-project/vllm/blob/275de34170654274616082721348b7edd9741d32/vllm/v1/worker/gpu_input_batch.py#L608-L685) 可以把尾部的 C 搬到 A 留出的第 0 行。现在两条有效记录集中在开头，行序为 C、B。若有新请求先复用了空位，这一步可能什么也不用搬。后端还可能要求[进一步调整次序](https://github.com/vllm-project/vllm/blob/275de34170654274616082721348b7edd9741d32/vllm/v1/worker/gpu_model_runner.py#L903-L915)。

<Holes />

换行涉及的内容远比请求号多。沿 [swap_states](https://github.com/vllm-project/vllm/blob/275de34170654274616082721348b7edd9741d32/vllm/v1/worker/gpu_input_batch.py#L501-L607) 找到词元、块表和随机数生成器。如果交换了词元却留下随机数状态，贪心请求可能一直正确，直到两个带独立种子的请求交错运行才暴露问题。即使要交换块表行，表中记录的物理页仍可原地保留。

## Model Runner V2 按索引收集当前批次

新版让 B 和 C 留在原槽。例如容量为四，原来 A、B、C 分别占 3、2、1。A 删除后，槽 3 回到空闲表。若这次要按 B、C 计算，设备读 `idx_mapping=[2,1]`。下一轮改按 C、B 计算，只需让本轮索引改成 `[1,2]`。B 和 C 的采样配置都不用跟着次序变化。

这种分离没有消除数据整理。读 [gather_batch_req_state](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1477-L1494)，主机要给每批排请求号、查一次索引和长度。设备会收集块表，紧凑写入输入编号和位置。执行完成后，又按索引把结果写回持久表。假如发现一条请求的温度错误，应该检查采样器按槽取值的地方。假如只有注意力读错前文，则应先检查这批收集到的块表和有效长度。两类故障都可能起于同一张索引。

## 如何比较两种设计的代价

令本轮请求数为 $R$，新算的词元数为 $N$。新版生成请求索引至少要处理 $R$ 个条目，构造逐行的位置和写槽要覆盖 $N$ 行。此外还有按块表宽度、后端格式和并行方式变化的收集工作。旧版则要看前后两轮成员差多少、空位是否被新请求填满、是否需要交换完整行。只看一次的 $R,N$ 无法判断哪一种省时。

可以从[第 5 章的混批](../../../../../examples/vllm/results/runner/chunk.txt)看出这种区别。第一轮 B、A，第二轮 A、B，成员完全相同，模型输入的排列已经改变。实测新版状态槽始终分别为 2 和 3。上图是给两代算法施加同一成员变化的推演，旧版的真实顺序还取决于后端。两版默认设置和设备实现都有变化，不能用这次运行宣称已经测得加速。
