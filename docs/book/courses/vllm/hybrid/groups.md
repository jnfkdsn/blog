---
description: 沿层号、组号、页号找到具体字节，区分共享底层分配、共享块表与联合查找。
keywords: vLLM、混合页池、缓存分组、KVCacheGroup、BlockPool、LBNHC、prefix_lookup_groups
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Grouping from './Grouping.vue'
</script>

# 24 层为什么有四张块表，却只查两组前缀

打开[设备上的缓存记录](../../../../../examples/vllm/results/hybrid/on/events.json)，`layout.groups` 有四项，每项的 `total_bytes` 都是 247,726,080。把四项相加，远远超过实验给的 240 MiB 预算。

沿着每层的张量找到底层存储，会发现 24 层引用同一块分配。四项描述的是这块内存的四种用法。**哪些层共用一张块表，哪个组在使用一个物理编号，查前缀时又有哪些组必须一起命中**，这三个问题要分开回答。

## 先按历史的使用方式分组

全注意力要留住前面所有页，递推层可以收回大部分旧状态。若两者共用一张块表，想给递推层释放一页，可能恰好把注意力还要读的数据也释放了。

[规划器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_planning.py#L143-L169)按管理策略、块长、并行分片方式和管理器支持的布局判断哪些层可以共用块表。先得到两个集合。全注意力 6 层，递推 18 层。若各用一张表，每个递推组块要存 18 份单层页，而注意力组只用得上 6 份。统一按 18 份分配，每次给注意力增加一块，就会空出 12 份。

[等大页的分组算法](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_planning.py#L364-L430)在这里选择每组 6 层。把 18 层递推按模型顺序列出来，按下标除以 3 的余数分组，得到三组。每个物理块现在都能容纳 6 份单层页。

| 块表所属组 | 组内各槽对应的层号，按槽 0 到 5 排列 |
|---|---|
| 0，递推 | 0、4、8、12、16、20 |
| 1，递推 | 1、5、9、13、17、21 |
| 2，递推 | 2、6、10、14、18、22 |
| 3，全注意力 | 3、7、11、15、19、23 |

这张表里，层 7 和层 11 在同一组，按同一个逻辑页号查到同一个物理编号。它们分别使用槽 1 和槽 2，所以各有自己的数据。层 4 与层 7 却在不同组，碰巧都排在槽 1。

## 混合页池里同一块显存的四种视图

本次使用 `LBNHC` 布局。显存里先分出六个层槽，每个槽都为 35 个物理编号留出空间。一个块号指向六个槽里同一列的六份内存，六份之间相隔一个层跨度。把单层页的字节数记为 $P$，槽 $j$ 和块号 $b$ 对应的起始字节相对整块分配的偏移为

$$
j\cdot (35P) + b\cdot P.
$$

[规划阶段](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_planning.py#L529-L576)填好偏移和两个跨度。[设备分配阶段](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/utils.py#L596-L647)申请一整块缓冲，再从中构造各层视图。这里所有组的初始偏移都是零。

<Grouping />

核对一个实际地址。A 用块 5 保存全注意力的第二页。层 7 位于槽 1，页首偏移为 $40P=47{,}185{,}920$ 字节。若读取 A 自己的位置 768，要再走 192 行。复用前 768 项的另一条请求恰好要停在这一行之前。每行 2,048 字节，K 从 47,579,136 字节处开始，V 紧随这一行的两个 K 头，再加 1,024 字节。

怎样看出 K、V 的先后？[运行记录](../../../../../examples/vllm/results/hybrid/on/events.json)中全注意力视图的形状为 `[35,2,576,512]`，第二轴选 K 或 V，第三轴选行。它们的步幅分别是 512 和 1,024 个 BF16 元素。按轴名从左到右猜连续次序，会把同一行的 K 和 V 误当成分开存放的两大片。

如果同时把块 5 分给组 0，层 4 的卷积历史就会从层 7 那一页的页首写起。共享的页池靠**统一分配块号**防止这样的冲突。等块 5 不再被使用，换给组 0 是允许的，届时同一片字节就可以按卷积历史和矩阵解释。

## 四张表只发起两类查找

一层的快照存在，并不能让整层网络跳过这段输入。对本模型，同一边界的 18 层递推状态缺一不可。为此，[协调器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L695-L717)先按[管理器配置、块长与解码上下文并行的分片标志](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/kv_cache_interface.py#L926-L939)合并查找，再把全注意力排到前面。这里没有并行分片，查找顺序为 `[3]`，然后 `[0,1,2]`。

第一批沿全注意力连续页查找。第二批用同一个前缀身份同时查询三组，只要其中一组没找到，[页池](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L179-L206)就不交出这批结果。三组命中的是同一个时刻，返回的却是三个不同页号。稍后可以[只移除组 1 的一个索引](./junction.md)，看它如何改变所有 24 层重新执行的范围。
