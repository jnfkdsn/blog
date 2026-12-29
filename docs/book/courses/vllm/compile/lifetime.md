---
description: 验证 FULL 输出视图被覆盖的时机，从持久缓冲、捕获池和跨流预取理解重用条件。
keywords: vLLM、CUDA Graph、输出视图、缓冲区寿命
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Borrowed from './Borrowed.vue'
</script>

# 重放输出、注意力计划和工作区各能保留多久

下面的代码想把两条请求的隐藏表示保存下来，稍后一起分析。

```python
first = run_fullgraph(desc)
saved.append(first)
process_other_requests()
second = run_fullgraph(desc)
saved.append(second)
```

`saved` 中有两个 Python 对象。第一次结果还在吗？

<Borrowed />

[单卡实验](../../../../../examples/vllm/compile/output.py)在运行器真实调用 `run_fullgraph` 的位置保留返回值，并立即执行 `clone()`。随后让 D 先处理一行新提示，再处理一行解码。分段执行后，原视图与副本仍然相同。第二次 FULL 之后，原视图和第二次的副本逐项相等，与第一次副本则有 [2044 个分量不同](../../../../../examples/vllm/results/compile/output.json)。保存引用能延长对象的寿命，却不能阻止它指向的存储被重新写入。

## 捕获时已经安排了向持久输出区的复制

[准备整图](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L710-L748)时，管理器在第一次需要时分配持久输出空间。捕获的工作包括把模型输出复制到这片空间的前 $T$ 行。新批次[重放后返回](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L884-L900) `self.hidden_states[:desc.num_tokens]`。这是一个视图。不同批次即使长度不等，使用的前几行也可能重叠。

正常生成只要在覆盖前完成后续读取即可。若另一个流上的评估任务要长时间读取，生产流要先让它知道数据已经就绪，下一次写入又要等它读完。另一种安排是在覆盖前复制真正要保留的行，让后续任务读独立副本。复制本身也要按正确的顺序完成。

## 计划缓冲既要更新有效部分，也要处理尾部

[第 13 章](../runner/plan.md)讨论过 FlashInfer 怎样根据本批长度生成计划。这里另看一条具体的 FULL 路径。FlashAttention 3 可能要提前生成调度元数据，给工作块分派任务。[构造器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L891-L952)按捕获可能覆盖的规模预留空间，并限制拆分数量，使中间结果有地方放。这里的提前排程与第 23 章的 AOT 编译文件分属两件事。

若大批之后来一个小批，简单地覆盖前 $n$ 项，剩余位置还含旧计划。假如录下来的启动网格比本次有效工作大，额外线程块就可能按旧计划写结果。[更新函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L834-L847)在复制新计划后还把其余部分清零。这给了我们一个检查后端的办法。除了看形状能否放下本批数据，还要看设备代码会读到哪一个位置，越过有效部分后会做什么。

本次 4060 的主干使用 FlashAttention 2。上面的 FA3 分析来自同版源码，输出覆盖的设备记录不涉及 FA3 调度元数据。

## 多张图共用捕获池时的先后关系

[捕获顺序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L478-L548)先分段再整段，同模式还会[从大规格开始](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L384-L394)。后面较小的图有机会利用已经分配的空间。分段包装器对部分[图内输出使用弱引用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L314-L355)，使内存管理器有机会复用存储。这种复用依赖上一次结果已经消费、相互覆盖的工作不会并发，不能据此让多条流任意同时重放。

提前搬运权重时还有一条容易忽略的依赖。从分段切换到 FULL，上一轮发到复制流的工作可能尚未结束。这些提交发生在图外，图内已经录好的事件未必等得到它们。因此[重放前](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L603-L617)要与已有预取同步，捕获时还要处理流的汇合。本次没有启用权重卸载，这一项说明的是额外的同步条件。

若以后需要整块更换工作区，旧图依赖的地址就可能不再成立。[重新捕获和普通的规格缺失](./failure.md)需要分开处理。
