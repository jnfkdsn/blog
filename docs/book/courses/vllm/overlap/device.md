---
description: 沿 Model Runner V2 追踪采样后的两条数据路径，用实际事件查询辨别复制完成、设备状态更新与 Future 取回。
keywords: vLLM、Model Runner V2、CUDA 流、copy_event、AsyncOutputFuture
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Streams from './Streams.vue'
</script>

# 设备上的下一行输入与主机上的采样结果如何分别就绪

对上一批的采样结果，有两位消费者。下一次模型调用要用它查嵌入表，主机上的调度器要用它更新序列、判断停止。若先把编号拷回 CPU，等 CPU 构造好下一次输入再送回设备，自回归计算的每一步就多了一次必须经过主机的往返。

Model Runner V2 把这条依赖分成两支。沿着编号 6602 的流向读实现，能看出哪一步必须等，哪一步可以独立前进。

## 在槽 3 中找到位置 16 的输入

第一批采样后，[postprocess_sampled](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1874-L1905) 把批内索引到状态槽的映射、采样编号和有效项数交给设备程序。对 A 来说，第一批的批内序号为 0，查映射得到槽 3。若本批对该请求有 $m>0$ 个有效输出，[更新程序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L609-L644)把第 $m-1$ 项写入槽 3 的 `last_sampled_tokens`，另把这 $m$ 项追加到完整序列。无效候选不能改变这个槽里的上次编号。

第二批需要读第 17 项，也就是从零计数的位置 16。[填输入的程序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L450-L481)先看该行是否已越过提示边界。提示范围内保留刚填好的提示编号。进入普通解码后，才按本批自己的映射找到槽 3，取出上次编号，写进 `input_ids`。

[记录末尾的设备快照](../../../../../examples/vllm/results/overlap/pair.txt)给出了两端的值。第一批的 `valid=[1]`、`last=[6602]`，第二批的 `slots=[3]`、`positions=[16]`、`ids=[6602]`。再查主机记录，第二批前向调用在事件 7 返回，第一批到事件 10 才确认。实际的值沿设备状态传递，调度器只需提前提供本次计算的位置、槽映射和页表。

## 复制流等待采样，主计算流继续更新状态

[采样函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2449-L2499)先构造 `AsyncOutput`，随后才调用上面的状态更新。在 [AsyncOutput 内部](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L144-L205)，复制流先用 `wait_stream(main_stream)` 建立依赖，再发起采样编号、有效项数以及按需返回的其他数据的复制，最后记录 `copy_event`。

这里“等主计算流”指等建立依赖时已经提交到主计算流的工作。随后排入主计算流的状态更新无需成为这次复制的前置条件。反过来，下一批在主计算流中消费刚更新的槽，也不必等主机取走复制的副本。两支都读采样结果，各自有后继消费者。

<Streams />

因此，单查 `copy_event` 可以判断这次复制走到了哪里，却不能单凭它认证后加到主计算流的所有工作。这个实现还允许[另行延长等待](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L196-L200)，让复制流再等一次并重新记录事件。讨论具体模型时，要查清该事件最后记录在哪里。本例没有草稿模型。

## Future 为什么能在复制完成后仍显示未完成

本次使用的 [UniProcExecutor](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/uniproc_executor.py#L76-L120) 在调用线程里执行 Worker 方法。普通返回值可以装进已经完成的 Future。遇到异步模型输出时，执行器改为返回 `AsyncOutputFuture`。它在 [result](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/uniproc_executor.py#L23-L39) 里才调用 `get_output`，同步复制事件，按有效项数截取列表，把整理好的结果或遇到的异常登记到 Future。

由此可以解释两次不同的观察。

1. 第一批采样调用刚返回，`copy_ready=true`，`done=false`。复制已经结束，尚无人取回整理好的 Python 结果。若在这里反复等待 `done()` 自己变真，这个后端没有另一个专门替它调用 `get_output` 的线程。
2. 第三批稍后被取回，`copy_before=false`，`copy_after=true`。调用前一次查询时复制尚未就绪，返回时主机已经可以使用结果。两次查询不提供等待时长，事件也可能在第一次查询后很快完成。

[采集器](../../../../../examples/vllm/overlap/capture.py)在设备上克隆输入和更新后的状态，额外记录主计算流事件，等实验结束再统一读取快照。因此文件末尾的 `device` 行按决定号回查，不能把文件中的打印位置当成执行时刻。[事件查询与同步](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)有不同作用。查询给出那个时刻的状态，同步则约束调用方何时继续。额外的克隆、事件和本机 WSL 的内存条件都会影响时序，复跑时就绪标志可以变，生产与消费的依赖仍应成立。
