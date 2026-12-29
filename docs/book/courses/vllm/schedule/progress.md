---
description: 沿一个分块提示和一个正在解码的请求，区分已知词元、已安排位置、在途工作和已经交付的输出。
keywords: num_computed_tokens、num_in_flight_tokens、Request、Scheduler、预填充、解码
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Progress from './Progress.vue'
</script>

# Request 的长度与计算进度怎样决定下一次输入

一条请求已经生成了十个词元，下一轮给它安排多少个输入位置？刚收到的十个词元是应用关心的进展。调度器还要知道，这些词元中有多少已经作为输入经过模型，哪些位置的结果现在仍能使用。

给一条长提示做预填充时，计算进度还可能远远领先于交付。用户可能一个词元也没收到，模型却已经处理了几千个位置。vLLM 用同一种方式描述这两种请求。

## 用半开区间表示本轮工作

本专题跟踪 vLLM 0.36.0 上的 Qwen3-1.7B。单卡、单组全注意力，调度器同步推进，不使用投机解码或外部缓存。先在**上一轮结果刚处理完**的时刻看一条正常运行的 [`Request`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L152-L199)。

把提示和已经选定的输出依次写在一起，长度记为 $n$。在 [`num_tokens`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L340-L351) 中，尚未生成的内容不占位置。比如提示有 17 项，要求最多生成 4 项，还没开始算时 $n=17$。引擎无法提前把未来的四个编号送入模型。

从位置 0 开始，假设前 $p$ 项已经有可继续使用的计算结果。这时 `num_computed_tokens` 为 $p$。下一个输入的位置正是 $p$。若要追上已知序列的末尾，还差 $n-p$ 行。调度器决定本轮计算其中的 $q$ 行，就把区间

$$
[p,\ p+q),\qquad 0<q\le n-p
$$

交给执行端。左端包含在内，右端留给下一次。这里一行对应一个输入位置，经过各层后会得到一个隐藏向量。它不表示一条请求，也不表示一次完整的模型调用。

## 预填充和解码怎样使用同一个进度

[这次运行](../../../../../examples/vllm/results/schedule/chunk.txt)同时加入 A 和 B。在[读者工程](../../../../../examples/labs/index.md#vllm)的 `examples/vllm` 下运行 `python3 schedule/read.py 5`，先看第一组 `chunk`。A 的提示有 17 项，B 的提示有 55 项。第一批各分到 17 行和 15 行。模型处理完后，A 在最后一行选出编号 220，B 还没处理到提示末尾。

<Progress />

A 的新编号已经进入已知序列，位置为 17。上一轮处理的是位置 0 到 16，缓存中还没有 220 对应的键和值。因此第二轮开始时 $n=18$，$p=17$。这一步只差一行。

B 已知的 55 项都来自提示。第一轮结束时 $n=55$，$p=15$。假如这一轮还能分到 31 行，B 就能把进度推进到 46，仍差 9 行。位置 46 的正确输入早已由用户给出。即使模型在位置 45 做了一次预测，也不能用预测替换它。

这解释了[运行队列中计算工作量的代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L876-L925)为什么可以同时处理两类请求。源码用 `num_tokens_with_spec` 加上 `num_output_placeholders` 再减进度。这里没有草稿，也没有预先占位的输出，前两项之和就是 $n$。对于仍要续写、刚选出一个新词元且历史完整的请求，这个差通常等于一。对于尚未完成提示的请求，差值可以很大。

## 为什么刚安排完，计算进度就已经增加

`schedule()` 的调用者还没有把本批交给模型时，[`_update_after_schedule`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2096-L2123) 已经把 $q$ 同时加到了两个字段上。取 B 的第二轮，注意每行的观察时刻。

| 观察时刻 | 已知 $n$ | `num_computed_tokens` | `num_in_flight_tokens` |
|---|---:|---:|---:|
| 调度之前 | 55 | 15 | 0 |
| 调度决定已经返回 | 55 | 46 | 31 |
| [调度器处理了模型返回](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2704-L2724) | 55 | 46 | 0 |

安排之后先把 31 行计入进度，后续调度才知道这段工作已经有人负责。与此同时，在途数记录了尚待处理的那一部分。第二行中的 46 表示这份决定覆盖到哪里。若在这里读取对象，然后从位置 46 准备本批输入，就会把本该送入的 31 项全部跳过。执行端收到的是单独保存的起点 15。

在这次无撤销、无抢占、至多一批在途的同步执行中，用进度减去在途数可以找回已处理完返回的边界。它无法告诉我们某条 GPU 指令的完成时刻。更不能把这条减法直接移到请求刚被抢占、仍有旧结果要处理的地方。

## 行数预算与 KV 容量怎样限制本轮输入

已知序列给出工作的上限。调度器还要把同一批的行数分给其他请求，并确认每一行写出的 K/V 有可用空间。给 B 的 31 行是这几项约束一起作用的结果。下一篇先让空间足够，只改变每批的行数。
