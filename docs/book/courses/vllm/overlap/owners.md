---
description: 沿同批的 A、B 追踪前端登记、调度请求、在途结果和执行端临时引用，辨认每份状态何时失效。
keywords: vLLM、EngineCore、RequestState、ExecuteModelState、AsyncOutput
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Ownership from './Ownership.vue'
</script>

# 多个批次在途时，一条请求的状态分别保存在何处

第 1 章让模型接着星期四写出 ` Friday,`。现在仍让 A 生成这两个词元，另带一条只要一个词元的 B。它们同时开始，B 在第一批就结束了。

在这份[单卡记录](../../../../../examples/vllm/results/overlap/duo.txt)里，可以把程序停在一个很短却很有用的间隙。第 11 号事件刚结束，调度器只剩 A，前端却还有 A 和 B 两个接收者。负责执行模型的进程里也还能查到 B，而且它占用的两张 KV 页都已经可以再分配了。

这三处观察各有用处。如果这时要向用户报告 B 的停止原因，应当去找结果包。如果要接纳一个新请求，调度器已经可以动用那两张页。如果要把新请求送入模型，还得查执行端准备在哪一步移除 B。

## 同名的 RequestState 服务于不同的操作

[第 1 章的职责图](../entry/engine.md)把引擎分成前端、核心和执行端。三者都能按内部请求号查找状态，但它们等待的消息不同。

- 前端的 [OutputProcessor](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L701-L733) 登记每条请求的 `RequestState`。它要把新增编号恢复成文本，决定这一次交付多少，并把结束原因送给调用者。核心算完了，结束通知还在路上，前端仍需要这项登记。
- 核心的调度器维护 [Request](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py)。它掌握提示、已经确认的输出、还可生成多少项以及已安排到哪个位置。KV 管理器另按请求号持有页引用。调度器结束 B 时就能归还这些引用。
- Worker 中的模型运行器维护另一种 [RequestState](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/states.py)。一个对象容纳许多条请求，编号先映射到状态槽，设备再按槽读取进度和上次采样结果。B 本轮没参加计算和 B 的槽可以交给别人，是两件需要分别表达的事。

<Ownership />

选择 B，依次看“首批确认”“交付 B 后”“交付 A 后”。第一次变化发生在调度器，第二次在前端，第三次才到执行端。反过来选择 A，会发现它在第一批尚未确认时已经多拿到了页 4。下一批读入位置 16，恰好跨过每页 16 项的边界。

页 4 的第一个 KV 写槽是 $4\times16=64$。这里容易把页内偏移正确当成写入正确。换成槽 48，偏移也为零，却会覆盖 B 的尾页。在[本次记录](../../../../../examples/vllm/results/overlap/duo.txt)中，复查程序按批次编号 `seq` 找到 `execute` 当时的页表，再按请求和位置逐行计算写槽。等主机读取首批结果时，A 的页表已经多出一页，用那时的表就看不出新页何时分给了 A。

[第 25 章](../compile/buffers.md)会遇到相同的 A，位置 16 确实写到了槽 48。两次运行的差别从 B 的结束时间就能看出来。

## 批次有自己的状态和寿命

B 曾占槽 2，A 占槽 3。两条请求的首批输入合计 33 行。第二批只剩 A 的一行，但槽 2 仍然登记着 B。要知道本次矩阵里有谁，应当读本批的 [InputBatch](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py)，从它的请求顺序和行边界回到槽号。直接遍历所有已登记的槽会多算一条请求。

另一个容易混淆的对象夹在前向和采样之间。Runner 在 [execute_model 尾部](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2318-L2347)把本批输入、隐藏状态等放入 `self.execute_model_state`。随后 [sample_tokens](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2349-L2369) 取出这些引用，把字段设回 `None`。这一步只解除了该字段对对象的引用，采样仍在使用其中的数据。

在日志里查 `held`，可以看到这一处临时引用的完整变化。

| 观察点 | 临时对象中的批输入 | Runner 已登记的请求 |
|---|---|---|
| 首批前向返回 | A、B | A、B |
| 首批采样调用返回 | 空 | A、B |
| 第二批前向返回 | A | A、B |
| 第二批采样调用返回 | 空 | A、B |

第二批前向写这个字段时，首批的结果还没有交给调度器。首批已从中取走所需的数据，后续取回结果依靠另一组对象。执行器交回的 `AsyncOutputFuture` 持有 [AsyncOutput](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L118-L206)，其中有待交给主机的采样数据和复制事件。**需要同时保留的是各批的结果与对应的调度决定。** 核心用下一篇的[批次队列](./queue.md)把它们配在一起。

这个设计有一个直接约束。假如第二批完成前向后，采样还得等待第一批的结果，那么这一个临时字段仍被第二批占着。此时即便队列还有空位，也不能继续让第三批前向覆盖它。第 17 章的[语法约束](./grammar.md)会实际遇到这种等待。

## 改变进程布局，哪些关系仍然成立

本例在同一个进程中运行。`LLMEngine` 直接调用核心，核心通过 `UniProcExecutor` 调用 Worker，Worker 持有模型运行器。把核心放进子进程以后，前端与核心之间传递请求和输出的调用要跨进程，前端就不能拿着调度器的 Python 对象随时读取状态。执行器和 Worker 仍可与核心同进程。

设备上还存在一个独立的次序。A 必须先选出 6602，才能把它作为位置 16 的输入。图中的主机先后顺序只说明何时提交了这两项工作。要验证消费的值来自哪次采样，需要再看[设备状态的写入和读取](./device.md)。

在[读者工程](../../../../../examples/labs/index.md#vllm)运行 `python3 overlap/read.py 16 --case duo --detail`。一份决定用 `seq` 串起计划、执行与确认，一条请求用内部编号跨批追踪。前者回答“取回的是哪次计算”，后者回答“这项结果现在还能交给谁”。
