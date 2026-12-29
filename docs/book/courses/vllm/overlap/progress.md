---
description: 从分块提示和连续解码推导调度公式，分清已安排的位置、在途输入行、输出占位和待确认步数。
keywords: vLLM、AsyncScheduler、num_computed_tokens、num_output_placeholders、分块预填充
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import AsyncProgress from './AsyncProgress.vue'
</script>

# 异步解码的进度如何从已知词元推到下一行

[第 5 章](../schedule/progress.md)用已经知道的序列长度减去已经覆盖的输入长度，得到了还需要计算的行数。在[深度二的记录](../../../../../examples/vllm/results/overlap/pair.txt)里，第二次安排刚结束，A 已知 16 项，`num_computed_tokens` 却到了 17。照原式相减会得到负一。

要理解这个差值，可以把两个问题分开。**哪个位置会成为输入？那个位置上究竟填哪个编号？** 在普通的自回归生成里，提示末行会选出一项。如果请求继续，它就占据下一个位置。即使主机还不知道选中的编号，也能为这个位置安排工作。

## 占位记录的是预计产出

先限定为一条没有投机候选、未被抢占的普通请求。记 $K$ 为调度器已经知道的序列长度，包括提示和确认的输出。记 $P$ 为已经安排了产生它们的计算、结果仍待确认的输出项数。源码称它为 `num_output_placeholders`。占位只存数量，不在已知编号数组末尾填一个任意词元。

如果这些输出都有效且请求继续，长度将达到 $K+P$。此前已经为前 $C$ 个位置安排了输入，$C$ 对应 `num_computed_tokens`。于是，从位置 $C$ 到 $K+P-1$ 都是还没安排的输入。候选行数就是

$$
N=K+P-C.
$$

在[调度器运行队列](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L882-L925)中，通式第一项写成 `num_tokens_with_spec`，还要容纳草稿。这一段没有草稿，所以等于 $K$。长度上限可能在求差前就让请求跳过本轮，行数预算、模型长度和可用页也会限制实际提交量。

假设本次安排了 $n$ 行。基础调度器[先更新](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2096-L2117) $C\leftarrow C+n$，同时把 $n$ 加入 `num_in_flight_tokens`，下文记为 $F$。它接下来比较新的 $C$ 和**还没加入本批产出的** $K+P$。

- $C<K+P$ 时，已经有明确来源的输入还没有处理完。这个提示块不承担预测下一项的任务。
- $C=K+P$ 时，本次恰好追到末行。[AsyncScheduler](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/async_scheduler.py#L18-L57) 为本批将产生的一项输出增加一个占位。

这样比较的次序很重要。如果先把本批产出也计进去，末行刚刚算完就又会显得还差一行。

<AsyncProgress />

## 一次确认同时结清两种数量

A 的 16 项提示正好一次算完。第一份决定安排后，$K=16,C=16,P=1$，于是 $N=1$。第二份决定安排位置 16，得到 $C=17,P=2$。这就是开头那个看似越界的 17。它计算在内的最后一行将读到第一批选出的 6602。

第一批确认时，调度器得到 6602，$K$ 从 16 增到 17，$P$ 从 2 降到 1，$K+P$ 保持 18。输入进度 $C$ 仍是 17。这个变化只把一份预计产出变成了已知编号，第二批依赖的输入位置没有移动。

在途输入 $F$ 的变化却是从 17 降到 1。调度器取出第一份决定中的行数，[扣掉 16 行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2705-L2722)。第一批处理了 16 行输入，产生一项输出。两个数量恰好在逐词解码阶段经常都为 1，才容易被当成同一个计数。

## 前一块没有输出，后一块已经有了占位

[分块记录](../../../../../examples/vllm/results/overlap/chunk.txt)把 55 行提示分成 32 和 23 行。第二块已经安排、第一块还没确认时，$F=55$，但 $P=1$。这个占位属于第二块。

此时第一块的采样张量中恰好也能读到 198。若只看编号，会误以为结果已到，可以把占位消掉。沿 `device` 事件看有效项数，第一块是 0，第二块才是 1。两次采样数值恰巧相同。第一块确认只扣回 32 行，$F$ 剩 23，$P$ 仍为 1。到下一次决定，位置 55 所需的输入仍有来源。

这也解释了另一个计数 `num_output_placeholder_steps`。它记录**贡献了占位的待确认步骤**，不包含只算了提示前半段的那一步。普通生成每个这样的步骤贡献一项，两个数相同。[投机验证](./limit.md)的一步可以先预订多项，届时要分别利用“最多可能得到几项”和“有几步至少会产出一项”。

以上推导只决定了要处理哪些位置。要真正让第二批在第一批确认之前就提交，还需要一条[不绕经主机的输入路径](./device.md)。
