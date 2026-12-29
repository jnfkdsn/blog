---
description: 用相同的 17 项探测请求测量整页命中，追踪提示尾行、填充草稿和真实写槽的区别。
keywords: vLLM、KV Cache、前缀缓存、整页命中、填充草稿
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import PublishedPage from './PublishedPage.vue'
</script>

# 投机写满一页以后，下一条请求能复用多少历史

A 的提示有 14 项，先输出 `1`，再输出 `2`，总长度正好 16。页表里能看到一张写满的页，位置 15 的键值也是目标模型真的算过的。若下一条请求需要这 16 项，是否就能命中一页？

## 发布之前有两道边界

[确认结果之后](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2804-L2827)，本例的调度器把 `num_computed_tokens - num_in_flight_tokens` 交给 `cache_blocks`。这个上限已经扣除了因拒绝和停止而撤回的工作。在这组单卡全注意力实验中，它表示请求允许用于前缀复用的计算长度。

页池还需要完整块的身份。[单类型管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L657-L684)在允许的计算长度与已有哈希覆盖长度中取较小值，再除以页长向下取整。如果拿到的是 15，即使已知编号足够组成 16 项的哈希，第一页也不能登记。如果是 17，当前只够一页，第二页的开头那一项还要等别的输入补齐。

<PublishedPage />

这也是为什么仅在设备端看 `writes` 不足以证明能命中。长度实验和正常生成在第二轮都写了 30、31、64，前两项落在物理页 1 的末尾，最后一项落在页 4 的开头。只有正常生成把发布上限推进到 17。停止实验在请求结束时最多允许 15，页 1 没有作为这个前缀登记。

## 多给探测请求一项输入

若恰好提交 16 项，直接查命中的实验会失败。普通生成需要一个位置计算下一项分数，[查找上限](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L342-L358)最多只能到 15，向下取整后也是零页。这样分不清上一条请求是否发布成功。

因此等前三条请求全部退出，再提交 **17 项**的 probe。它保留 A 当初的 14 项提示，接上 `123`。所有组内对照都保持探测输入不变。前 16 项相同，位置 16 的 `3` 可以单独用来产生分数。对于提前停止的 A，最后的 `3` 是 probe 自备的输入。

| A 的运行 | A 第二轮发布上限 | 后来的实际命中 | probe 实际输入行数 |
|---|---:|---:|---:|
| [固定语法，生成七项](../../../../../examples/vllm/results/generation/async.json) | 17 | 16 | 3 |
| [固定语法，上限两项](../../../../../examples/vllm/results/generation/limit.json) | 15 | 0 | 17 |
| [重复串，继续生成](../../../../../examples/vllm/results/generation/repeat.json) | 17 | 16 | 3 |
| [重复串，遇 2 停止](../../../../../examples/vllm/results/generation/stop.json) | 15 | 0 | 17 |

表中第二列是 A **当轮**的上限。继续生成的请求后来还会推进，结束时仍只有一个完整的 16 项块。`lookup` 事件记录的是后一个请求实际取得的命中长度和页号。它不依赖我们对上限的推算。

A 归还页 1 和页 4 后，页池仍可把有缓存身份的空闲块用于命中。[回收代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L833-L886)区分有缓存身份和没有缓存身份的块。本例页池一共 36 块，含一个保留的空块，最后 35 块空闲。这个数字说明可分配空间恢复了，不能说明所有缓存身份都消失了。

## 只缺一项输入，为什么执行了三行

在不投机的[普通对照](../../../../../examples/vllm/results/generation/plain.json)中，命中 16 项后确实只输入位置 16。开启投机以后，probe 的首批输入为编号 `[18,0,0]`，位置 `[16,17,18]`。它才刚加入引擎，谁已经给它猜了两项？

没有人。[新请求的补齐逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1494-L1518)发现只剩提示末行，批次条件、长度和预算也允许，于是补成统一的三行解码形状。此处是 eager 运行，同样会经过这条调度逻辑。看到三行不能据此推断命中了 CUDA Graph。

[收集验证输入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L108-L139)时，每行用实际位置减去局部预测序号，恢复首个预测输入的位置。三行分别得到 $16-0$、$17-1$、$18-2$，都小于提示长度 17。局部序号大于零的两行因此被标为 −1。即使输入缓冲区里放着 0，也不能把它当成查表算法提议的词元 0。

最后只选出一个编号 19，设备从 16 推到 17。按模型输入行数算是 3，按新覆盖的历史算是 1，按真实提议算是 0。同一条记录可以同时支持这三个数字。衡量投机收益之前，要先选对[计数的对象](./work.md)。
