---
description: 沿 X、Y、Z 的实际引用变化，解释页何时可回收、为什么仍能命中，以及双向链表怎样支持任意摘除。
keywords: BlockPool、KVCacheBlock、FreeKVCacheBlockQueue、ref_cnt、引用计数、空闲链表
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Pool from './Pool.vue'
</script>

# 引用计数、空闲队列与 KV 页的释放

在上一批里，X 和 Y 都要读取页 1、2，各有一页保存自己的后缀。Y 只生成一项，先于 X 结束。它已经不再拥有任何页，X 却还需要它刚刚使用过的两页。引擎怎样归还 Y 的空间，又不破坏 X 的历史？

## 请求表、空闲队列和缓存索引

[`KVCacheManager`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L430-L450) 向调度器提供查找、分配和释放接口。内部的[协调器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L136-L163)把工作分到各个缓存组。本例只有一组，组管理器用 `req_to_blocks` 保存每条请求的有序块表。表项指向[块池中的页对象](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_utils.py#L158-L184)。X 和 Y 的第一个表项指向同一个对象，该对象的 `ref_cnt` 在本例中就是持有这页的请求数。

引擎还要回答两个方向不同的问题。要给新内容找空间，可以取哪一页？要找某段已经算过的历史，有哪一页保存了它？第一个问题由空闲队列负责，第二个问题由缓存索引负责。同一页可以同时出现在两处。

<Pool />

在图中选“X 结束”。页 1 的引用数已经为零。此时收到与 X 提示相同的 Z，只需取回页 1、2，再找一页计算余下的一项。如果没有 Z，缓存池也可以把 1、2 当作待分配的空间。**空闲表示没有活动引用，索引表示仍可找到原来的内容。** 一页拥有这两种性质并不矛盾。

## 共享页何时进入空闲队列，又怎样重新取得引用

按[原始事件](../../../../../examples/vllm/results/schedule/share.txt)依次读第二轮的 `decision`、`settled`，再读第三轮的 `settled` 和第四轮的 `allocate`。

1. Y 结束。[释放](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L743-L752)时从表尾开始走，即 4、2、1。页 4 从一个引用减为零，页 2 和 1 从两个减为一个。只有页 4 回到队列，空闲数从 13 增到 14。
2. X 结束。按 3、2、1 归还，三页都减到零。页 3 不满一块，这次没有缓存键，和刚才的页 4 一样，排在可优先分配的一端。页 2、1 仍有缓存键，被追加到队尾。实际顺序是 `[3,4,5,…,17,2,1]`。
3. Z 进入。查找先得到页 1、2。分配通过后，[`touch`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L809-L827) 在增加引用之前将这两页从空闲队列摘除。随后队首的页 3 分给新的一行。空闲数回到 14。

同样是命中两页，Y 进入时只取走一页空闲空间，Z 进入时却取走了三页。差别来自命中页原先有没有持有者。

## 双向链表如何从队列中间摘除命中页

分给 Z 的页 3 在队首，取走它很容易。命中的两页恰巧在队尾。若请求的前缀更短、其他请求随后释放了许多页，它要找的那一页就可能在队列中间。

查缓存索引能拿到具体的页对象。在[侵入式双向链表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_utils.py#L247-L289)中，前后指针直接保存在这个对象上。摘除时把前一项的后继指向后一项，再把后一项的前驱指回前一项，最后清掉本页的队列指针。两端有哨兵，中间和首尾可以用[同一段代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_utils.py#L396-L428)处理。已经拿到对象时，摘除一页只要常数次改指针。取回 $k$ 页仍要逐页更新引用。

[归还路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L847-L874)还会区分有键与无键的页。无键页可以先复用，带键页在本例中排到后面，尽量留给可能到来的读者。只有实际选去承载别的内容时，旧键才会随重新分配而被移除。整个过程都在已分配的缓存池内完成，归还一页不会让进程持有的显存立刻减少。
