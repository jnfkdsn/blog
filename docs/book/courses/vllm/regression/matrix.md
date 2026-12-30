---
description: 用两个批次对照同步、异步、即时执行、编译与局部修改，沿实际在途队列和重放调用证明改到了目标分支。
keywords: vLLM、异步调度、批次队列、CUDA Graph、因子实验
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import BatchProof from './BatchProof.vue'
</script>

# 异步调度与编译重放对批次执行的影响

第一次运行，A 的下一个输入写到了槽 48。打开异步调度和编译，写入位置变成了 64。巧合的是，分段图恰好也把首批输入补到了 64 行。这里有三个独立的量。请求内的位置决定模型在续写哪段历史，物理槽决定写到哪里，重放规格决定程序处理多少行。

## 怎样区分调度的影响和执行方式的影响

[两个现成的输入](../../../../../examples/vllm/entry/prompts.json)已经足够。A 有 16 个提示 token，要生成两项。B 有 17 个，只生成一项。把它们按 A、B 的顺序一起交给引擎。第一批既能跨过 32 行的分段图边界，又让 A 刚好写满一页。下一步 A 需要新页，B 却已经用完它的页。**B 的完成何时对分配器可见**，会改变 A 可以拿到哪些页。

固定单卡、BF16、贪心采样、每页 16 项、512 MiB 的 KV 预算。模型为 Qwen3-1.7B，每批上限 192 行、四条请求。沿着[启动配置](../../../../../examples/vllm/regression/engine.py)先做两行两列的实验。每一条边只改变一组条件。

| 调度 | 即时执行 | 开启编译和重放 |
|---|---|---|
| 同步 | [SE](../../../../../examples/vllm/results/regression/se.json) | [SG](../../../../../examples/vllm/results/regression/sg.json) |
| 异步 | [AE](../../../../../examples/vllm/results/regression/ae.json) | [AG](../../../../../examples/vllm/results/regression/ag.json) |

从左到右一起改变了模型程序、可用的图和补齐方式。若要判断[上一节的策略](./policy.md)，得再开第五个进程 [Guard](../../../../../examples/vllm/results/regression/guard.json)，保留 AG 的异步调度、编译和捕获，只在命中条件时改写最终选择。把 SE 直接与 Guard 相减，任何一项变化都可能被错算成补丁效果。

<BatchProof />

## 在两个时刻查看在途队列

[同步执行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L699-L743)在前一批结果更新完之后调度下一批。[带队列的路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L761-L890)可以先安排新工作，再取出较早的输出。队列容量为二只说明有空间，实际可能从未填入第二批。

[观测程序](../../../../../examples/vllm/regression/observe.py)在每次调度返回时给计划编号。第一批计划给 A 分页 1，给 B 分页 2 和 3。计划二返回时，同步两组已经确认第一批，只剩页 1 和重新分给 A 的页 3 各有一个引用。异步三组的队列里还有计划一，页 2 和 3 仍归 B，A 取得页 4。随后确认第一批时，队列里又能看到计划二。此时页 2 和 3 才回到空闲集合。

这证明两批的**生存期**确有交叠。两个前向的 GPU 内核是否同时执行，得看[设备时间线](./timeline.md)。同样，A 的第二项能提前安排，依赖 Runner 使用上一次在设备上得到的编号。只看调度器的预计进度无法验证这个输入。

## 从描述符核对到实际重放

每次 `prepare_inputs` 收到的描述符记作 `route`。从本轮调度开始，到取出采样 logits 为止，另数一遍 `torch.cuda.CUDAGraph.replay` 的调用。这里不包括初始捕获。

| 运行条件 | A、B 首批 | A 单独续写 |
|---|---|---|
| SE、AE | 33 行，零次 | 1 行，零次 |
| SG、AG | 64 行，29 次 | 1 行，一次 |
| Guard | 33 行，零次 | 1 行，一次 |

AG 的 29 次来自[分段执行](../compile/desc.md)，不是 29 个请求或 29 个 GPU 内核。Guard 首批没有重放，解码仍是整图。再把提示换成一条 42 行或 43 行的输入。前者从 29 次变成零次，后者仍是 29 次。假如两者都变成零次，就该先排查整条图路径是否意外关闭。

观测会插入设备复制，改变进度。这里记录的是确实出现过的一组执行顺序。下一节把相同的逻辑工作从这些物理差异中[逐项还原](./oracle.md)，再移除观测进行计时。
