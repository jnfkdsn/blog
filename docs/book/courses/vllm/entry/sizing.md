---
description: 沿同一次启动从显存比例推到 882 块初估，复算预热后的预算、分段映射粒度和最终 832 块。
keywords: gpu_memory_utilization、ExtensibleKVCache、虚拟地址、物理显存、内存对齐
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import BlockBudget from './BlockBudget.vue'
</script>

# 自动显存测算与预热后的 KV 容量

把上一节的 96 MiB 设置删去，其余引擎参数保持不变。这次给整个实例的显存比例是 0.60。Worker 初次估计有约 1545 MiB 可以留给 KV，按每块 1.75 MiB 算能放 882 块。引擎最终只建立了 832 块的池。

少掉的 50 块发生在两个不同的步骤。可以用 `python3 read.py 2` 跟着[这一次启动的记录](../../../../../examples/vllm/results/entry/budget/front.txt)复算，下面统一使用 MiB，除法取整以原始字节为准。

## 第一次估计覆盖了什么

`gpu_memory_utilization` 给出的是整个实例的使用比例。普通单卡路径的[预算计算](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/utils.py#L792-L806)从设备报告的总显存开始。本次报告 8187.5 MiB，启动快照中空闲 7034 MiB。实例目标为 $8187.5\times0.60=4912.5$ MiB。不能再乘一次空闲比例。

[第一次测量](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/utils/mem_utils.py#L359-L376)将启动前后的空闲量变化作为常驻消耗，再为中途出现、测量结束时已经消失的峰值留出空间。这里尤其要避免把权重算两遍。

| 量 | 读数 | 含义 |
|---|---:|---|
| 模型装载时测得 | 3292.305 | 有助于解释内存去了哪里，已计入下面的总消耗 |
| `consumed` | 3358 | 从设备快照得到的总消耗 |
| `peak_extra` | 9.282 | 此次为瞬时需要留出的额外空间，设备图估计为零 |
| `kv` | 1545.218 | $4912.5-3358-9.282$ |

在这份[缓存计划](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L333-L410)里，882 是最初为可扩展缓存保留的容量。虚拟地址可以先排好，只有需要使用的部分才真正映射到物理显存。这样预热时就能使用稳定的地址，后续仍能根据实测增加物理存储。这条路径要求[平台和配置支持](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L3629-L3665)，上一节显式指定字节数时就没有启用它。

## 预热之后，怎样把已经分给 KV 的空间算回来

初始化期间引擎已经给 KV 映射了 56 MiB。预热结束清理分配器缓存后，设备空闲 3620 MiB。若把初始空闲与当前空闲直接相减，会把这 56 MiB 也算成与 KV 竞争的开销。我们想求的是 KV **总共**能占多少，先从已占用量里扣除它。

$$
7034-3620-56=3358\ \mathrm{MiB}.
$$

此时有两道上限。[`measure_kv_cache_bytes`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/extensible_kv_cache.py#L633-L659)同时考虑实例预算和整个设备的安全余量。

- 在实例预算内，扣除非 KV 消耗后还可使用 $4912.5-3358=1554.5$ MiB。
- 从设备看，空闲与已映射 KV 合计 $3620+56=3676$ MiB。本次保留余量为 1024 MiB，设备一侧允许 2652 MiB。当前实现取固定下限与瞬时峰值的 75% 中的较大者，在本机是固定下限起作用。

取较小的 1554.5 MiB。预热期间，瞬时分配峰值和 PyTorch 保留空间的增量分别约 57.94、60 MiB。两者描述可能重叠的内存需要，程序按较大者再留约 60 MiB。最终可用约 1494.50 MiB，即 1,567,097,344 字节。按内容量看，只够 854 个整块。到这里解释了前 28 块。

## 物理映射为什么还会减少 22 块

看记录中 `measured` 之后那次 `fit`。28 层各自有一个段，每增加一块，每段需要 64 KiB。设备每段按 2 MiB 的粒度映射物理内存。一个粒度恰好能放该层 32 块的内容。

因此要装下 $b$ 块，各段分别向上取整后合计需要

$$
P(b)=28\times2\,\mathrm{MiB}\times\left\lceil b/32\right\rceil .
$$

这里的取整在每个段内发生。不能先将各层的内容合并再取一次整。$P(832)=1456$ MiB，$P(833)=1512$ MiB。多加一块，就必须让 28 个段分别多映射一个粒度。剩余约 38.5 MiB，距离下一档还差约 17.5 MiB。

<BlockBudget />

在[映射代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/extensible_kv_cache.py#L321-L335)中，`blocks_within` 从内容量和保留容量允许的上限往下找，直到物理用量合适。最终还要由[核心确认各执行端都能接受的块数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_planning.py#L1556-L1592)。本次只有一个执行端。池中 832 块，扣除空块，831 块可分配。

## 从启动日志回到实际服务

启动时可以看到 `13,312 tokens`，恰好是 $832\times16$。用它除以 192 还能得到约 69.33。这个数是容量比值，既没有扣掉空块，也没有施加本次四条序列的调度上限。若用它预测同时服务多少用户，还缺少请求的长短、到达情况、共享与等待目标。

这份结果还有一个实际用途。若希望从 832 增加到 833 块，单看内容量，手头的预算早已足够。按真实映射计算，增加 17 MiB 仍然不够，多给 18 MiB 则一次能映射到 864 块。运行 `python3 read.py 2 --delta-mib 18` 可以在保留容量和段布局不变的假设下复算。换一种布局、换一次预热，甚至让其他进程同时分配显存，都可能改变结果。此时应重新读记录中的段步长、粒度和两次快照。
