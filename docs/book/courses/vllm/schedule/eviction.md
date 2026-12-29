---
description: 从块表尾部释放的顺序推导哪些历史先被驱逐，说明全局队列、重复副本和重新引用何时会改变预测。
keywords: LRU、eviction、cache_full_blocks、BlockHashToBlockMap、touch、缓存驱逐
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import SameStep from './SameStep.vue'
</script>

# 释放、驱逐与覆盖如何改变可复用的前缀

一次请求结束后，所有页的引用数都可能降到零。下一条请求很快到来，能否继续读到那份历史，取决于两次使用之间有哪些页被取走。

先看一个常见的分配顺序。旧请求有四张连续的整页，按逻辑顺序对应物理页 `[6,3,9,5]`。它独占这些页，每页都有可复用的键。池中还有两张无键的空闲页 7 和 8。还没有其他请求触碰这些页。

## 从尾部归还，对前缀有什么好处

[组管理器逆序归还](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L743-L752)，[页池把有键页追加到队尾](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L847-L874)。现在的队列从头到尾是

```text
7  8  |  5  9  3  6
无键     旧请求从尾到头
```

假设另一个请求不共享内容，取走四页。前两次只取走无键页，后两次取走页 5、9。旧请求留下的是逻辑起点处的页 6、3，仍能连续读 32 项。若按逻辑顺序归还，同样取走四页会带走页 6、3。剩下两页还保存着数据，旧请求从头查找却会在第一步停止。

可以把这个理由写成一个小的最优性结论。旧历史共 $k$ 页，必须牺牲其中 $e$ 页，没有副本。无论选择哪几页，最多留下 $k-e$ 页连续前缀。恰好从尾部牺牲 $e$ 页能达到上界。这个结论只涉及**同一条历史的一组候选页**。它没有说全局最该牺牲哪条请求的历史。

## 旧键在哪里失效

对照 [`get_new_blocks`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L702-L744)，取空闲页先从队首成批摘除。发现页上仍有旧键时，[`_maybe_evict_cached_block`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L786-L807)解除旧索引与这张页的关系。接着新请求获得引用，新的内容可以占用这个地址。

这段代码在主机上改变元数据。此刻旧张量的某些字节可能原样存在。查找已经不能再把这个地址作为那张旧页返回。反方向也一样，[`allocate_slots` 末尾](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L696-L710)可以根据已知词元为即将算满的块安排索引登记，此时调度决定甚至可能还没有交给执行器。算满的范围还要截在已确定词元的末尾，未来可能被拒绝的草稿不能直接算进去。

比如[分块提示](../../../../../examples/vllm/results/schedule/chunk.txt)第一轮调度完成时，A 的第一页已有键，B 的 15 项还没有整页键。接下来才是本轮 `inputs`。这些字段能说明分配器承诺用什么位置保存哪一段输入，不能充当 GPU 写入完成的信号。本专题在同步的批次边界复查下一轮交给设备的块表与位置。它们能定位历史的地址，不能单独证明每次访存读到了正确的数值。

## 同一批请求能否读到刚登记、尚未写入的整页

把[第 6 章](./address.md)的 X 和 Y 改成[在第一轮一起提交](../../../../../examples/vllm/results/schedule/together.txt)。启动时没有任何缓存。调度器先给 X 安排 33 行，再查 Y。Y 已经命中 32 项，只需执行末尾三行。批次一共 36 行，恰好省下了两条提示共有的 32 行。

更有意思的是设备上的次序。执行端把 Y 的三行放在最前，X 的 33 行排在后面。Y 的查询需要 X 提供的历史，为什么还能排在 X 前面？

<SameStep />

批内下标只描述向量放在哪里。对这次选用的 [FlashAttention 后端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L526-L529)，每层先把这批新生成的 K/V [按槽号写入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L1622-L1655)，再让注意力使用缓存。[调用处](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L606-L646)把更新操作的返回值作为依赖传给注意力。Y 不必等 X 走完整个模型，只要到达每一层时，该层所需的键和值已经写好。

在第一层，X 的前 32 个位置能独立于两条后缀算出 K/V。经过因果注意力后，这些位置的输出也不受后缀影响，因而下一层可以沿用同样的分工。只有 X 负责写共享页。Y 从位置 32 开始写自己的页 4，即使 X 的位置 32 也已写入页 3，Y 的查询也不会看到它。

运行 `python3 schedule/read.py 6 --case together`，可以核对 Y 的写入槽为 64–66，X 为 16–48。两种提交方式下，Y 的首个输出都是 82。设备回读给出了输入与寻址，图中的层内先后根据源码推演。相同的一个输出编号不能证明所有分数相等。

[组管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L283-L296)还说明了一个限制。若只命中半页，需要在前向之前把页内的有效部分复制到私有页，复制时就必须能读到源数据。等到本层注意力之前才写入，对这种写时复制已经太晚。[第 27 章](../hybrid/readiness.md)会用两张同样覆盖所需位置的页，检验执行端此刻能读哪一张。

## 哪些因素改变全局驱逐顺序

缓存页进入空闲队列后，越早进入的通常越早被取走，形成按使用先后近似 LRU 的效果。这里有几个很具体的限定。

- 当某个读者重新取得引用时，页会离开队列。等最后一位读者释放，才会取得新的队列位置。
- 共享页可能根本没有和其余页一起归还。刚才的逆序只约束同一次实际进入队列的页。
- 无键页优先复用。同一键有副本时，失去一张物理页也不等同于失去一段前缀。

所以，预测旧请求能复用多少，应该先在它被释放的时刻读出队列，沿接下来的分配追踪旧键还剩哪些副本，最后回到原来的逻辑顺序上找连续前缀。第 9 章会把这个过程用在一次被抢占的请求上。在此之前，还有一种会让复用缩短、却完全不需要驱逐的情形。请求本身可能需要更早的预测分数。
