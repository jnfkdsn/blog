---
description: 从调度器的边界选择追到 Gated DeltaNet 内核，验证十八层短卷积和递推矩阵写入了哪一页。
keywords: vLLM、GDN、检查点、递推快照、MambaPrefillCheckpointExporter、Gated DeltaNet、页内命中、状态导出
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Checkpoint from './Checkpoint.vue'
</script>

# 一次 769 行的预填充怎样另存前 768 项的状态

给 Qwen3.5-2B 一条 769 项的提示 A。希望它既算完提示，给出下一项的分数，又留下前 768 项的状态，供别的续写使用。

对全注意力，写完最后一行之后，前 768 项的 KV 都还在。对递推层，处理完位置 768，矩阵已经从 $S_{768}$ 更新到了 $S_{769}$。**如果只允许在整个前向结束时读取最终矩阵，就得在 768 处分两次执行，或者放弃这份快照。**

[实际记录](../../../../../examples/vllm/results/hybrid/on/events.json)里，A 的首次前向一次处理了 `[0,769)`。快照在计算进行到中途时就已经单独保存。

## 选择一个能被后续请求使用的边界

本实验没有草稿模型，构造前缀身份无需额外向后看，匹配单位为 64。对长度为 $n$ 的普通提示，把最后一行留给取分，末尾可复用的对齐位置为

$$
t=64\left\lfloor\frac{n-1}{64}\right\rfloor.
$$

因此长度 769 选到 768，长度恰为 768 却只选到 704。这个公式只计算[提示尾部的候选](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/kv_cache_interface.py#L712-L738)，已经存在的旧页、能否在一次前向里导出、其他原因造成的分段都还没有考虑。

在[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L663-L711)和[递推管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L2306-L2343)里，能否内部导出有共同的判据。设本段处理 $[a,b)$，起点须按哈希单元对齐，目标至少比起点多一个单元，并且严格早于段尾。目标到起点的距离还要满足内核的检查点对齐。这里 768 相对起点 0 是 64 的倍数，且小于 769，所有条件都成立。

<Checkpoint />

目标恰在段尾时，最后状态本身就停在目标位置，无需再请求一次内部导出。若目标位于段内却不满足这些条件，调度器还要检查是否应当提前结束这一段。分段预算、旧命中、分支位置都会影响最后的决定。

## 工作状态留在块表里，快照另有去处

[递推管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L2564-L2623)为每组快照单独申请一个块。交给执行端的计划只有两个重要数字，**距离本段开头多少行，写到哪个物理块**。对照 A 的第一次调度可以把两份去处同时列出来。

| 组 | 请求执行中使用的块表 | 本段额外导出 |
|---|---|---|
| 递推 0 | `[0,1]` | 偏移 768，块 6 |
| 递推 1 | `[0,2]` | 偏移 768，块 7 |
| 递推 2 | `[0,3]` | 偏移 768，块 8 |
| 全注意力 3 | `[4,5]` | 在已有的第二页登记长度 768 |

三个 0 表示没有为长度 576 单独保留递推状态。一次前向跨过 576，并不要求在这个时刻停下。块 1、2、3 里的状态要走到长度 769，以后还会继续更新。块 6、7、8 则专门保存长度 768，不能跟着一起前进。

[全注意力管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L999-L1034)在这里仅为提示尾部最后一个可复用的页内边界登记索引，不逐个登记 640、704。物理块 5 里还保存着 A 自己的最后一行。后续请求获准读取到哪里，必须连同命中长度一起判断。

## GDN 内核怎样同时交出检查点与最终状态

[运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1742-L1748)先把请求号换成批内行号。[检查点元数据](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/mamba/checkpoint.py#L47-L86)将偏移和目标块号按实际参与预填充的行排好。随后，每一层都有自己的目标视图。共享块号 6 的六层写的是六个不同层槽。

这次走的是 [Triton/FLA 预填充分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L3130-L3181)。递推内核接收 `checkpoint_offsets` 与一块额外的状态缓冲。它交回本段末尾的状态，同时把指定边界的矩阵放进缓冲。随后[导出内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/mamba/checkpoint.py#L195-L252)把矩阵和卷积窗口写入快照。

这里的窗口取自**卷积以前**的 Q、K、V 投影。位置 768 尚未参与这份快照，所以取的是第 765、766、767 行。若直接复制本段结束时的卷积窗口，得到的会是 766、767、768。形状和字节数一样，第一条续写的输入却已经变了。

[逐层采集](../../../../../examples/vllm/hybrid/lineage.py)在导出函数返回后读取目标视图，逐项对照原始投影的三行和内部检查点缓冲。A 的 18 层都走到了这个分支，两份内容均相等。[记录中的 `exports`](../../../../../examples/vllm/results/hybrid/lineage/events.json)可以看到 6、7、8 各出现六次。这个检查证实了写入的来源。要证明这些历史确实能支持后续计算，还需要让另一个请求读它们。
