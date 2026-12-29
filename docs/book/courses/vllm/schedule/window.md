---
description: 对比 FCFS 与缓存感知准入，验证排序探测、实际命中和剩余行数的差别，再观察次序如何改变可保留的历史。
keywords: cache_aware_admission_window、cache_aware_admission_threshold、get_num_cached_tokens、FCFS、准入窗口
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Window from './Window.vue'
</script>

# 等待队列按缓存排序，为什么会先选工作量更大的请求

一个请求只需算一行，另一个需要算 81 行。只有一个运行名额时，先算哪条？如果希望短请求尽早结束，答案很明确。但先执行的请求还可能驱逐后面那条请求需要的页。**顺序有时会改变工作量本身。**

## 为什么要在准入前多查一次

假设一个新提示没有任何命中，另一个提示大部分已经留在池里。如果先为新提示分配页，可能刚好覆盖后一个提示的前缀。反过来，让后者先取得这些页的引用，就有机会少算很多行。这是[上游测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/core/test_scheduler.py#L1633-L1670)特意构造的情形。

vLLM 的[可选配置](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/scheduler.py#L277-L297) `cache_aware_admission_window` 给等待队列设一个向前看的窗口。默认值是 0。本版[只有 FCFS 且启用前缀缓存](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L451-L463)才使用这个窗口。还要检查块池使用率，低于阈值时不排。本次设为 0.0，使没有活动引用、但仍有许多可复用页的池也会触发实验。

[排序代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3189-L3228)取队首至多 $W$ 个请求，只挑出状态为 `WAITING` 且计算进度为零的槽位。先按探测长度从大到小排，相同时保持原来的次序，再填回选中的槽位。被抢占的请求不会作为普通候选参加排名。若只有一个候选，跳过探测即可。不能把它理解成每轮给所有请求重排优先级。

## 排序探测与实际复用为什么相差 80 行

在[窗口为 2 的记录](../../../../../examples/vllm/results/schedule/window.txt)中，先用 129 项的提示建立八页缓存。后面依次试四对请求，每次仅有一个运行名额，行数和空间都足以单独完成其中任何一条。先看第六、七轮的 `UFrom63` 和 `VFrom63`。先提交 U，它使用前 113 项，只续写一项。再提交 V，它使用完整 129 项，要给从目标 64 开始的后缀计分，显式允许读缓存。

<Window />

为 U 探测时，最后一行留下，最多跳过 112 项，正好七页。真正分配时还是 112 项。对 V，[`get_num_cached_tokens`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L262-L286) 先检查是否允许查找。若上限为零就返回零。否则这次探测使用的是 $n-1$，这里为 128。**正的读取上限 63 没有参与这次取小。**

真正准备执行时，[`get_computed_blocks`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L340-L358) 会应用 63 的限制，只有 48 项可以跳过。于是 V 的探测结果比 U 多一页，实际却要算 $129-48=81$ 行。执行时没有跳过用来计分的行，改变的是入场顺序。

[关闭窗口](../../../../../examples/vllm/results/schedule/fifo.txt)后先算 U，再算 V。打开窗口先算 V，随后 U 仍然能复用 112 项。两次总工作量都是 82 行。U 等待的轮次增加了，但本实验启用了同步回读，没有测服务时延。

第六轮记录里还有一个容易引起误解的细节。V 的分配驱逐了页 8 到 4，为什么 U 在第七轮仍能读到七页？前一对请求中，`VDefault` 不读缓存却重新计算了完整提示，同一批键已经有了副本。第五轮结束时，`pool.keys` 中的页 4 和 12 都带着键 4。

再看第六轮。页 4 失去旧键，页 12 幸存。与此同时，V 从位置 48 重新执行，第四块恰好从这里开始。它又在页 17 上登记了键 4。到这轮结束，页 12 与 17 都可以提供第四块。第七轮 `lookup.pages` 给出 `[1,2,3,12,13,14,15]`。这与[索引保留先登记的可用副本](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L65-L96)一致。

这两条线索回答不同的问题。U 最终用了哪一页，要看幸存副本的次序。U 是否仍有足够长的前缀，还要考虑 V 刚刚补回的块。假如只移除页 12 这一份副本，页 17 仍然可以提供同一段历史。

## 调整准入顺序能否保住常驻前缀

换两条都只需生成一项的请求。先用 161 项建立十张带键页，空闲队列另有七张无键页。现在先提交 Cold，它要为 160 个新位置分配十页。再提交 Warm，它与预热的输入完全相同。一次仍只能运行一条。

[按到达顺序](../../../../../examples/vllm/results/schedule/arrival.txt)时，Cold 用完七张无键页，还会从队首取走三张带键页。它们对应旧历史的最后三块。Warm 只剩七个连续块可读，要算 $161-112=49$ 行。[按缓存排序](../../../../../examples/vllm/results/schedule/protect.txt)时，Warm 先接回十个块，只算最后一行就能结束。后续 Cold 仍算 160 行。总输入从 209 行降到 161 行。

由此可以分清三种目标。保护现有缓存，关心后续分配会夺走哪些页。优先完成剩余工作少的请求，关心实际能跳过多少行和余下工作的代价。控制等待时间，还需要考虑到达过程、探测开销和被不断推迟的请求。即使把探测改成精确的可读长度，这三个目标也不会自动一致。
