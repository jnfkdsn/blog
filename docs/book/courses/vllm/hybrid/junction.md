---
description: 移除一组递推状态的索引，观察共享分支开关如何改变预填充分段和后继请求的恢复位置。
keywords: vLLM、分叉、检查点、enable_mamba_shared_prefix_checkpoint、共享前缀、Marconi、shared_prefix_boundary、快照保留
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Junction from './Junction.vue'
</script>

# 缺失的递推快照怎样改变下一条请求的重算范围

让三条请求依次到来。A 有 769 项，B 有 927 项，C 有 771 项。三者共享前 768 项，从位置 768 起各不相同。它们都是人为构造的词元序列，便于准确控制分叉位置。用 `python3 hybrid/read.py branch` 可按调度顺序查看每次实际送入的行。

如果 A 留下的四组历史都在，B 可以直接从 768 开始。现在只改一个条件。A 完成后，调用[页池的驱逐接口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L876-L895)，移除**组 1 在长度 768 的索引**。这模拟一个旧块失去复用资格。其余页仍然保留，输入也不改变。

## 能证明前缀相同，却无法从这里继续

[开关开启的采集](../../../../../examples/vllm/results/hybrid/on/events.json)在 `seed` 中重新跑了一次 A，再执行驱逐。读 `B.lookup.keys`，可以看到与 B 前缀身份相符的页。横线表示这个组在相应长度没有可查的块。

| 边界 | 全注意力 3 | 递推 0 | 递推 1 | 递推 2 |
|---|---:|---:|---:|---:|
| 576 | 10 | — | — | — |
| 768 | 11 | 12 | — | 14 |

就全注意力而言，块 10 加上块 11 的前 192 行，足以支持从 768 继续。三组递推一起查时，768 缺一份，576 又没有快照。继续向左也找不到。因此 B 实际能跳过的长度为 0。

为什么全注意力已有的 768 行也要重算？这条执行路径把统一的起点交给模型主干。第 0、1、2 层要先产生各位置的隐藏表示，下一个全注意力层也要为这些位置算出结果，才能把输入交给后面的递推层。仅有旧 K、V 没有各层的输出。若想让一部分层越过这段输入，就需要额外保存激活，或重新设计各层的计算与交接。

## 保留这次查找暴露出来的分支

[协调器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L789-L854)记下查找过程中实际见过的最长结果 $L$，最终共同命中为 $h$。它额外返回 $L-h$。[KVCacheManager](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L341-L379)在差额非零时把两者相加，得到 `shared_prefix_boundary`。这里 $L=768$，$h=0$。边界 768 告诉调度器，另一条请求走过这一段，值得考虑在那里补存状态。

这个边界来自**索引中可以观察到的共享**。做一个对照，把 A 的长度从 769 改到 927，仍然只共享前 768 项。长提示登记的页内尾部变成 896，那里已经分叉。查询 B 时只能看到第一整页的 576，不能仅凭请求之间的真实重合长度推断会登记 768。[`long → branch → repeat` 的记录](../../../../../examples/vllm/results/hybrid/on/events.json)中，即使开启了下面的选项，最后一次也只命中 576。

<Junction />

回到 A 只有 769 项的实验。两次从新进程启动，除 [`enable_mamba_shared_prefix_checkpoint`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/cache.py#L342-L352) 外使用相同设置。这个选项默认关闭，打开它还需要[允许页内命中](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L178-L188)。

| 观察项 | [关闭](../../../../../examples/vllm/results/hybrid/off/events.json) | [开启](../../../../../examples/vllm/results/hybrid/on/events.json) |
|---|---|---|
| B 的共同命中 | 0 | 0 |
| B 的两段提示 | 576 行，351 行 | 768 行，159 行 |
| B 第二段的内部导出 | 偏移 320，即长度 896 | 偏移 128，即长度 896 |
| C 的共同命中 | 576 | 768 |
| C 还需处理 | 195 行 | 3 行 |

[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L712-L756)在关闭时把分支向下取整到物理块边界。开启后，可以把这次实际观察到的 768 当作停点。[递推管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L2866-L2923)也允许在这个页内位置登记状态。只改调度器而不改登记条件，B 虽然会在正确的位置停一次，C 来时照样找不到它。

B 仍然处理了全部 927 项。C 的最后三项是它独有的输入，两种安排都要算。关闭选项时，C 还得重算位置 576 到 767 的 192 行，合计 195 行。B 在 768 处保留快照，省下的正是 C 的这 192 行。第二段另存的 896 则对应 B 自己的提示尾部。一个请求可以同时为两个不同的后继边界留下历史。

## 保存哪些分支才划算

[Marconi 对分支的研究](https://arxiv.org/pdf/2411.19379v3#page=6)有一个重要观察。即使暂时不知道哪些输入前缀以后会重用，也可以在再次观察到相同前缀时保存递推状态，让后来的请求受益。在 vLLM 这条路径上，可以直接看到观察边界、分段和状态登记三者如何配合。这里的页池和索引不能直接套用论文整套树结构和驱逐算法。

本例中，两条路径的 B 都分成两段。打开选项改变了停在哪里，额外的复制和占用也随之变化。若后续请求只共享前 600 项，保存在 768 的矩阵并不能支持它从 576 开始。早一点停下反而可能更有用。

因此，比较策略时要看后续分叉位置的分布、快照到再次被使用之前是否仍有空间保留、实际节省了多少次什么形状的计算。[有限预算下的放置问题](../../inference-systems/recovery/placement.md)给出一种分析方法。这里的实测说明分段与命中发生了变化，不能将 192 行直接换成服务时延的降幅。
