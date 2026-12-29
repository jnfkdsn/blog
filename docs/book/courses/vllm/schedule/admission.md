---
description: 从页的集合变化推出容量不等式，区分整段输入的准入检查、本轮实际分配和下一轮的增长。
keywords: allocate_slots、scheduler_reserve_full_isl、watermark、准入、可驱逐页、get_num_blocks_to_allocate
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Capacity from './Capacity.vue'
</script>

# 命中页也占容量，KVCacheManager 怎样判断能否入批

一条请求命中了八页历史，只要再算一行。空闲队列里恰好有八页。它能入批吗？

若命中的八页刚由另一个请求交还，八页都在这条队列里。把它们指派给新请求，队列就空了。再为新的一行找第九页，空间不足。若命中的八页仍由另一个请求持有，取用它们只需增加引用，空闲队列可以完整地留给其他用途。

## 从空闲集合的变化推导容量条件

仍用单组全注意力和整页命中。考虑一个尚未持有任何页、要从队列进入运行的请求。设命中 $k$ 个连续整页，页长 $b$，本轮另外计算 $q>0$ 行。已有历史占满了这 $k$ 页，新内容需要 $w=\lceil q/b\rceil$ 页。设命中页集合为 $H$，当前空闲集合为 $F$。

一旦准入，$H$ 中每一页都必须有引用。真正从空闲队列中移走的命中页有 $r=|H\cap F|$ 张。余下 $|F|-r$ 张才能分配给新内容。所以，在没有其他预留和限制时，本轮实际分配要求

$$
r+w\le |F|.
$$

这里没有把 $k$ 全部加上。已经有人持有的 $k-r$ 张共享页，原本就不在 $F$ 里。也不能只检查 $w$。重新拿到一张可驱逐的页，虽然省去了它的计算，仍要占用它的存储。

<Capacity />

[组管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L352-L395)先算还缺多少新页，再加上要从空闲队列取回的命中页。对于继续运行的请求，普通路径已有自己的块表，不再从头查缓存。若已持有 $a$ 页、进度为 $p$，追加 $q$ 行需要补的页数为

$$
\max(0,\lceil(p+q)/b\rceil-a).
$$

例如在[第二轮的 B](../../../../../examples/vllm/results/schedule/chunk.txt)中，$p=15$，$q=31$，要覆盖 46 项，共三页。已有一页，这次补两页。若只写一行，原页的最后一个槽就够了。

## 完整提示的容量检查与分块分配

回到第一轮刚为 A 分配完页的时刻。B 还在等待，55 项提示本轮只处理 15 行。若只为这 15 行找位置，一页就够。但如果连已知提示都放不下，B 很快就可能在申请下一块时被迫让出刚拿到的页。

本版[默认开启](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/scheduler.py#L232-L243) `scheduler_reserve_full_isl`。[等待分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1642-L1665)把它传给 `full_sequence_must_fit`。在[完整长度检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L583-L611)里，管理器用请求**目前已知**的全部长度估算需求，B 需要四页。如果只有三页空闲，即使当轮的一页拿得到，这次准入也会失败。

检查通过后，[真正申请的长度](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L629-L682)又回到本轮覆盖的范围。记录里 B 的 `given` 是 `[3]`。其余三页没有立即从队列划出。下一轮仍需重新检查，也没有为所有未来可能生成的内容预留空间。这一点会决定第 9 章的抢占发生在什么时候。

## 准入水位为哪些请求保留空间

假设开启 `watermark`。本版把[比例乘总页数并向下取整](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L216-L220)。在[已有运行请求时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L572-L579)，等待和被抢占的请求进入时还需要留下这份余量。继续运行的请求可以使用它。

以 $f$ 表示空闲数，$m$ 为这次适用的水位页数。对本例这条新请求，若完整输入还需要 $w_{\rm full}$ 张新页，开启检查就要求 $r+w_{\rm full}+m\le f$。而当轮的实际分配要求 $r+w+m\le f$。若另有 `reserved_blocks`，实际分配还会在[计算可用空间](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L641-L670)时扣掉它。本次没有这类预留，也没有额外回收机制。

容量检查排在增加引用之前。看到一次查找返回八页，随后 `allocate_slots` 返回 `None`，要按失败前的队列继续推下一步。读者工程把失败写成 `null`。成功而恰好无需补页写成 `[]`。两者都没给出新页号，只有后一种允许执行。
