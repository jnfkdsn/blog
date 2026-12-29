---
description: 由两种状态的字节数和内核对齐推导块长，区分物理分配、前缀匹配与快照写入。
keywords: vLLM、页大小、prefix_match_unit、FLA、块对齐
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Alignment from './Alignment.vue'
</script>

# Qwen3.5-2B 的混合缓存为什么把块长对齐到 576

如果全注意力仍按 16 个位置一页分配，一层的一页只占 32 KiB。同一个页号若要改给递推层存快照，连三行卷积历史都塞不下。

一种直接的设计是分两个池，各自选合适的页长。麻烦在于引擎启动时未必知道下一批请求的形态。长序列会持续增加全注意力的 KV，递推层则可能只保留工作状态和少数快照。若改成许多短分支同时续写，每条分支又都得有可写的递推状态。总空闲显存足够，一侧仍可能因为份额用完而拒绝请求。

vLLM 在这台机器上使用同一批空闲块。要让一个编号退回池里后能交给另一类层，先要解决它对应的字节范围。

## 从 530 向上对齐到 576

先只看一层。用 $a$ 表示一个全注意力位置的字节数，$s$ 表示一份递推快照的字节数。装入 $b$ 个位置的页要满足 $ba\ge s$。代入[上一节的值](./history.md)，块长至少是 530。

还需要看两处内核约束。

- 本次全注意力使用 FlashAttention 2。这个配置的[后端声明](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L519-L526)允许 16 的倍数。单看这个条件，544 已经足够。
- 递推层在预填充内部导出状态。所选的 [Triton/FLA 路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1067-L1096)按 [64 行一块](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/third_party/flash_linear_attention/ops/utils.py#L32)计算。引擎希望落在物理块边界的快照也符合导出条件。

在本配置中，两者共同要求的对齐单位是 64。512 还不够，往后一个单位就是 576。[平台的混合对齐逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/platforms/interface.py#L1151-L1259)会考虑已有块长和后端约束。对这里等大单层页、默认块长的情形，可以写成

$$
b=u\left\lceil\frac{s}{ua}\right\rceil,
\qquad u=64.
$$

<Alignment />

全注意力页长 $576\times 2{,}048=1{,}179{,}648$ 字节。递推层使用其中的 1,085,440 字节，余下 94,208 字节留空。启动日志报告增加了 8.68%，分母是原本的状态大小。若问分配的整页有多少没有使用，分母换成整页大小，答案是 7.99%。这份差额和注意力末页只写了一部分是两件事。

## 物理页长决定分配，匹配粒度决定能问到哪里

现在有一个 769 项提示 A。全注意力每层占两页，第二页从位置 576 开始。后续请求如果与 A 共享前 768 项，理论上可以复用第一整页，再复用第二页开头的 192 项。

只按物理页尾为前缀建索引，查询只能得到长度 576。为研究页内命中，实验显式设置 [`prefix_match_unit=64`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/cache.py#L220-L235)。这样请求会为 64、128、……、768 等前缀计算身份，查询**有机会**落在 768。缓存仍按 576 个位置拨出一页。前缀缩短到 768，也不会把剩下的 384 个位置自动分给其他请求。

这里有两个数碰巧都是 64。一个来自 GDN 的计算分块，另一个由我们指定，用于前缀查找。前者限制计算途中能导出哪些状态。后者决定用哪些前缀身份去查表，还要通过[各组的兼容性检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L638-L693)。即使匹配粒度允许，也没有承诺每隔 64 项就写一份矩阵。

比如 A 的长度 640 边界也对齐。翻到[实际记录](../../../../../examples/vllm/results/hybrid/on/events.json)，在 `requests.hit.lookup.keys` 下能找到 576、768，找不到 640。后文会看到引擎[怎样选中 768](./checkpoint.md)，以及为什么同样长的公共前缀，有时只能从 576 重新开始。

## 换一个后端时，先找出它采用的布局

上述推导用到一个具体决定，即让两类层的单层页一样大。它方便后面按相同跨度解释内存。vLLM 也有[让不同大小的层页共同装进一个块](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_planning.py#L757-L793)的路径，需要外层按块排列，并受模型与布局支持的限制。此时应该比较各组每个块所占的总字节数。

因此，估算新模型的块长时，先看它报出的状态形状、精度与布局，再看后端能处理的块长。把 576 写成所有混合模型的固有参数，会连第一步的内存估算都算错。
