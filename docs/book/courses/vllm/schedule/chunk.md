---
description: 用 32 行和 64 行两份批次记录，推导运行队列与等待队列的先后，解释短请求何时能加入。
keywords: Chunked Prefill、Continuous Batching、FCFS、max_num_batched_tokens、max_num_seqs、long_prefill_token_threshold
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import BatchRows from './BatchRows.vue'
</script>

# 连续批处理怎样分配解码行与分块预填充

连续批处理允许请求在相邻两次模型调用之间加入或退出。这样，短请求完成后，空出的容量可以立即服务后来者。分块预填充则允许一条长提示跨过多次调用。把两者合起来，正在解码的请求和只处理了一部分提示的请求就会共同留在运行队列里。

## 调度器可以用多少行

先看一个只改变行数的实验。A、B 一起到达，提示分别长 17、55，各生成 4 项和 2 项。第一轮结束后提交 C，提示长 9，只生成一项。三条请求互不共享前缀。最多同时运行 4 条，最多容纳 192 个位置的单条上下文，缓存够用。现在限制一次前向的总行数。

[初始化](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L151-L168)时，`max_num_seqs` 限制能容纳的请求数，还可以单独限制活跃数。`max_num_batched_tokens` 限制一批总共能送入多少位置。两条请求各处理 16 行，与一条请求处理 32 行，输入行数相同，占用的请求名额不同。

[每轮开始](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L819-L837)时，调度器还会单独取出可安排的行数 `max_num_scheduled_tokens`。本实验没有另设这个值，它沿用批输入上限。没有草稿或额外占位，两份行数预算按同一速度减少。下文才可以把它们合称为本轮剩余预算 $T$。

## 先续算运行中的请求，再从等待队列接纳

在本例的 [FCFS 调度](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L867-L889)中，先按运行列表的次序考虑尚未结束的请求。每成功安排一条，就[扣除它使用的行数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1092-L1100)。随后才有机会[从等待队列接纳请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1168-L1228)。这次没有抢占、外部加载或特别的排序规则。

第一轮开始时无人运行。A 在前，得到 17 行。若 $T$ 最初为 32，留下 15 行。B 需要 55 行，分块预填充允许它先使用这 15 行。B 由此也成了运行中的请求，尽管它还没交付过一个词元。

第二轮有两条运行请求和刚来的 C。A 使用 1 行，B 还差 40 行。按 $q=\min(n-p,T)$，B 得到余下 31 行，C 继续等待。这时引擎仍有两个活跃名额，限制它的是行数。

第三轮开始时，B 只差 9 行。A 与 B 共用 10 行，剩下 22 行，C 的 9 行第一次能加入。三条请求同时交付结果，C 当场结束。

<BatchRows />

## 批预算翻倍，为什么总轮数没有减少

将[每批 32 行](../../../../../examples/vllm/results/schedule/chunk.txt)换成[每批 64 行](../../../../../examples/vllm/results/schedule/wide.txt)。A 仍然先得到 17 行，B 这次能得到 47 行。第二轮只需再算 A 的 1 行和 B 的 8 行，C 可以立即加入。B 和 C 的首次输出都提前了一轮。

A 每得到一个输出，才有下一步的输入。生成四项至少需要四次有先后依赖的前向。这里两次运行都达到这个下限。增大批次没有继续缩短 A 的依赖链。

还可以做一个守恒检查。提示长度为 $m$，生成 $g$ 项，无复用和重复执行，最后一项直接交付。总输入行数为 $m+g-1$。三条请求分别需要 20、56、9 行，合计 85。两次运行把这 85 行放进不同的批次。每批耗时取决于形状和实际执行，不能把“提前一轮”直接换算成毫秒。

## 长提示阈值与分块开关如何影响新请求

“先解码再预填充”能描述不少常见批次，却不足以预测一条已经分块的长提示。在本例中，即使把 C 缩成一个位置，它仍然要等到第三轮，因为 B 已经在运行队列中，排在 C 之前。运行队列内部也可能有未完成的预填充排在解码之前。

若要让 C 有机会提前进入，可以限制长提示一次占用的行数。读[长预填充阈值](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3487-L3499)和[本轮截取](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1518-L1535)时，要把首轮也重算一遍。例如把固定阈值设为 20，仍用 32 行预算。第一轮 A 和 B 各得 17 和 15 行。第二轮 A 得一行，B 最多得 20 行，剩下 11 行，C 的九行就装得下。这是根据当前分支的推算。

这个上限有适用条件。只有一条符合条件的请求时，本版返回 0，表示不额外截短。若启用自适应阈值，还会取配置值和按请求均分预算后向下取整的较大者。实验中的两份记录都没有额外限制长提示。
## 关闭分块时，启动预算与本轮余量有何区别

不能沿用这次实验的所有数字，只把 `enable_chunked_prefill` 改成 `False`。本版的[启动检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/scheduler.py#L462-L474)要求关闭分块时，批输入上限至少能容纳最大上下文。固定 `max_model_len=192`，构造 `SchedulerConfig` 时，32 和 64 都会被拒绝。改成 192 才能通过这一项检查。

能单独容纳一条完整提示，并不保证每轮都还有足够的**剩余预算**。例如每批最多 192 行，先为别的请求安排了 150 行，还剩 42 行。队首是一段未命中缓存的 55 项提示，且空间足够。在上述[等待分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1519-L1535)中，允许分块就可以先处理 42 行。关闭分块则在这里停止从队首接纳，留到下一轮重新判断。
