---
description: 沿 SyncMPClient、输入队列和结果队列追一次 ADD，分清发送返回、核心登记和客户端收包发生在哪里。
keywords: 多进程、IPC、ZeroMQ、Msgpack、SyncMPClient、InprocClient、EngineCoreProc
updated: 2026-12-29
pageClass: compact-tables
---

# 从同进程调用到跨进程消息，谁在驱动引擎

把前端停在 `engine.add_request(...)` 的下一行，不再调用 `step()`，模型还会继续生成吗？

在第 1 章的运行中，前端停下来，负责驱动模型的循环也停下来了。若引擎核心位于另一个进程，只要请求已经到达，它就能在调用者停顿期间执行，甚至完成整个请求。两种情况下，调用者都可以写同一段同步代码。

## 同进程的 get_output 会直接执行核心

先看 [`InprocClient`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L437-L451)。`add_request` 直接调用核心的预处理与登记方法。正常返回后，请求已经交给本进程内的核心。`get_output` 才调用核心的 `step_fn`。所以应用按顺序添加 A、B，再第一次取结果时，调度器已经可以看到两条请求。

这条路径特别适合单步调试。在一个调用栈内，可以从 `LLMEngine.step` 一直走到 `EngineCore.step`。切换到 [`SyncMPClient`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L1012) 后，如果继续在前端的 `get_output` 里寻找模型调用，会发现自己停在一个等待操作上。

## 一条 ADD 怎样到达另一个进程

跨进程通信需要让接收者能独立恢复请求。直接交出前端的 Python 对象地址没有意义。这个版本在进程间使用 ZeroMQ，消息中携带操作类型及编码后的数据。下面只考虑一个前端和一个核心。

| 消息经过的位置 | 谁在处理 | 执行什么工作 |
|---|---|---|
| 前端进程 | 调用线程 | 编码并发送 ADD |
| 核心进程 | 输入线程 | 解码、预处理，放入输入队列 |
| 核心进程 | 核心循环 | 登记请求，调度并执行，将输出放入结果队列 |
| 核心进程 | 输出线程 | 编码结果，发往对应的前端 |
| 前端进程 | 接收线程 | 解码，放进前端本地结果队列 |
| 前端进程 | 调用线程 | `get_output` 从本地队列取走结果 |

顺着一次提交，有三个容易设错的断点。

1. [`SyncMPClient.add_request`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L1099-L1126) 先准备消息。对于 Python 整数列表形式的提示，[`_with_packed_prompt`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L88-L95)保留前端原件，把发出的那份改用连续的 `int32` 数组。[编码器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/serial_utils.py#L135-L155)可以把较大的数据与控制信息分帧传递。多帧仍属于一次请求。
2. [核心输入线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2296)从套接字读取消息，对 ADD 解码、预处理，再放入本进程的输入队列。此时它还可能排在其他操作之后。
3. [核心循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L1863-L1926)取出待处理的命令，[处理 ADD](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2058-L2070)时才把请求登记给核心。实验中的 `accepted` 记在这次登记返回以后。

第一步的发送调用不等待第三步的确认。即使已经登记，请求还要等调度器安排。实验的 `send` 记在进入提交调用时，`accepted` 记在核心登记以后，`scheduled` 说明第一次获得工作的位置。若只有 `send`，还要排查提交本身和中间的传递。若已经 `accepted` 却没有出现在任何一份调度决定里，应当先看队列和预算。

## 两个进程各有一条结果队列

[核心循环执行一步](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L1948-L1962)，按客户端将输出放入核心侧的结果队列。另有[输出线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2408)处理编码和发送。核心可以回去继续处理输入或安排工作。

前端有自己的[接收线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L1046-L1097)。它解码后把普通生成结果放进 `outputs_queue`。`get_output()` 等这条本地队列里的下一份结果。**Sync 描述调用者等结果的方式。** 核心是否能独立工作，还要看执行循环在哪个进程里。

这仍然是一张卡、一份模型。核对[跨进程实验](../../../../../examples/vllm/results/entry/mp-sync/core.txt)的第一条记录，执行器依旧是 `UniProcExecutor`。将来用多张卡时，核心怎样向多个 Worker 发出同一轮任务，是另一层通信。

## 两份记录能够证明怎样的先后关系

在这次[前端记录](../../../../../examples/vllm/results/entry/mp-sync/front.txt)中，事件 4 是发送 B，事件 6 是收取 A 的首项。在[核心记录](../../../../../examples/vllm/results/entry/mp-sync/core.txt)中，事件 5 已经确认 A 的首项，事件 6 才完成 B 的登记。

两份记录各自从 0 编号。不能把它们合并后按数字排序。同一进程内有程序顺序，跨进程则沿匹配的消息建立顺序。例如核心生成 A 的首项，必定先于前端拿到这一项。B 在前端发出，必定先于核心完成 B 的登记。两组关系合起来，仍然无法判定前端发送 B 和核心确认 A 这两件事谁先发生。

想判断 B 来不来得及参与第一批，其实不需要给两台时钟做校准。关键的两个事件都在核心里。第一批在事件 2 已安排，B 在事件 6 才登记。
