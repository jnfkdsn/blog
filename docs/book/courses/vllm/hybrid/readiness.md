---
description: 用三个相同长度的命中检验复制源何时可读，区分换用旧尾页、延后分配和延后回收。
keywords: vLLM、页内查找、部分页、get_computed_blocks、未物化块、部分命中、写时复制、allocate_slots
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Ready from './Ready.vue'
</script>

# 前缀已经命中，为什么这一轮还不能分配

[上一节](./copy.md)看到，复制可能是下一次前向开始之前必须完成的第一件事。这会引入一条比“先写后读”更具体的时间限制。

假设请求甲准备计算全注意力的一整页，管理器已经把页号和前缀身份登记起来。请求乙在同一次调度中命中了这页的前半段，需要复制出自己的尾页。按执行顺序，乙的复制发生在本批模型前向之前，而甲要在前向里面才会写出 KV。即使把甲排在乙前面，只要两者同属这次提交，复制时也拿不到甲的计算结果。

## 同批共享整页时，为什么来得及写入

[第 7 章](../schedule/eviction.md)的 Y 恰好也命中了本批才登记的历史。X 要从头计算 33 项，Y 跳过相同的前 32 项，直接引用页 1 和页 2。甚至在[执行端的 36 行输入](../runner/pages.md)里，Y 的三行还排在 X 前面。

把某一层写出 X 的键和值作为时间分界。两条路径**第一次读取这些数据**的时刻不同。

| 路径 | 前向开始前 | 这一层写入 KV | 这一层计算注意力 |
|---|---|---|---|
| Y 直接共享整页 | 只准备页号 | X 写出页 1、2，Y 写自己的页 4 | Y 读取刚写好的共享页 |
| 乙需要私有尾页 | **复制就要读源页** | 甲到这里才写出源页 | 乙将从副本读取 |

在第一行所用的[第 13 章 FlashAttention 路径](../runner/flash.md)上，整批这一层的 K、V 先写入，注意力随后读取。[第 21 章的 `kv_cache_dummy_dep`](../compile/dependency.md)把这条写后读依赖表达在图中。第二行若强行复制，后来即使甲已经写对了源页，乙的副本也不会随之更新。把甲的输入行移到前面无济于事。

因而要检查的是第一个消费者。整页能直接共享，靠的是这条路径在写入之后才读取它。一个完整的递推快照如果要用作本次计算的初态，也可能和尾页复制一样，等不到本批的写入。

## 同一个位置有两种候选来源

用一次只有 9 个输入的[管理器实验](../../../../../examples/vllm/hybrid/partial.py)拆开这件事。全注意力与递推各有一组，块长都是 8，匹配单位为 2。我们在真实块池里准备三项记录，不运行模型。

- 块 1 可以提供长度 6 的全注意力尾部。第一组对照保留它，第二组撤去这项选择。
- 块 2 对应长度 6 的递推快照。
- 块 3 对应长度 8 的全注意力。它在本轮新登记，尚不能供模型前向之前的复制读取。

全注意力查到了 8。递推层只能提供 6，所以共同长度被截到 6。块 3 的容量足够覆盖前 6 行，可这 6 行还没写出来。

[协调器截表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L814-L845)时，如果末页要做页内截断，且原先找到的块本轮刚登记，就用**截短后的身份**再问一次页池。第一种情况能重新找到已写好的块 1，于是本轮就可以复制。第二种情况没有这样的替代来源。

<Ready />

[三次记录](../../../../../examples/vllm/results/hybrid/partial.json)中，`get_computed_blocks` 都返回 6。实际调用 `allocate_slots`，只有第一种能在本轮拿到分配。第二种返回 `None`，池里仍有空闲块，数量也没有因这次尝试减少。

第三种条件下，块 1 仍在，晚到的却是递推块 2。完整的递推快照也要在前向开始时就能读取，因为它是这段计算的初态。不能靠换一份全注意力尾页补上缺失的矩阵。

## 查找、准入和执行各自保证哪件事

查找阶段给出缓存身份和理论上可复用的长度。准备接纳请求时，[各组分别检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L464-L482)采用这组块会不会过早读取本轮的新内容。对[一般尾页](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L283-L295)，这里关心是否要提前复制。对[递推层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L2346-L2356)，连整块初态也要检查。只要其中一项不满足，[分配入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L559-L568)就暂不接纳。

实验中我们用 `new_step_starts()` 建立下一个调度轮次，再以同一份命中尝试分配。两组推迟的请求都成功了。第二组现在安排 3 → 4 和 2 → 6 两次复制。这验证了主机对页身份与轮次的处理。程序没有为这些小页写入真实模型状态，也没有模拟 GPU 已经执行了多久。

[清除本轮登记标记](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L207-L214)并不执行设备同步。真实引擎还依靠批次提交与设备工作之间的先后关系。若把预复制搬到另一条流，必须重新确认上一批的写入对它可见。仅看主机步号会漏掉这条依赖。

## 能把八行截成六行，为什么直接查六行却会落空

再做一次[独立查找](../../../../../examples/vllm/hybrid/partial.py)。仍采用第二种安排，等到下一轮，块 3 已经可读，块 2 里有长度 6 的递推状态。先不分配，只改变 `get_computed_blocks` 的上限。

| 查找上限 | 全注意力登记的长度 | 两组返回的块 | 共同命中 |
|---:|---|---|---:|
| 8 | 8 | 3 和 2 | 6 |
| 6 | 8 | 均为空 | 0 |
| 6 | 8、6 | 1 和 2 | 6 |

前两次查询之间，页池的内容没有变化。上限为 8 时，管理器能找到整页，再按递推组的要求把可读长度截到 6。上限改成 6，[全注意力查找](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L941-L978)就跳过整页，只查 6、4、2 这几个页内边界，全部落空。最后才补上块 1，登记长度 6，第三次查询就成功了。

这给[共同恢复点的证明](./search.md)划出了一条边界。已拿到的完整 KV 可以截短来用，但不保证每个较短的位置都登记过可查的键。对照 `python3 hybrid/read.py lookup` 的最后三行，第一条路径保留了先前找出的块，第二条从索引重新开始。

## 已经选好的复制源还要保留多久

还有反方向的约束。即使复制源在查找时已经有效，也不能让一次取消把它提早分给别的请求。[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1929-L1946)收集复制两端和独立检查点需要临时保留的块。存在未完成的在途工作时，[回收逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3646-L3672)可以等相应批次结束后再交还页池。

这是[在途批次](../overlap/owners.md)里学过的区别。前向开始时，引擎要确认生产者来得及写完。释放一页之前，引擎还要确认最后一个消费者已经用完。前者决定从哪一轮起能用，后者决定到哪一轮后才能重用它的空间。
