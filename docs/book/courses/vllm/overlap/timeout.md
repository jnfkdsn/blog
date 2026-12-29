---
description: 对同一个等待中的生成任务使用两次零时限等待，查明哪一次真的退订，以及为什么后续请求还能成功。
keywords: AsyncLLM、asyncio.wait_for、shield、CancelledError、请求撤销
updated: 2026-12-29
pageClass: compact-tables
---

# 调用者超时，生成任务会被取消吗

客户端说“超时了”，可能只是一个等待操作没有在期限内完成。请求是否还在生成，取决于超时发生在哪一层、取消信号传给了谁。一个等待者放弃结果，和整个引擎不能再产生结果，对同机的其他用户有完全不同的后果。

本章用一个独立前端和一个核心子进程做实验。核心使用 `UniProcExecutor`，Worker 与核心同进程。先让一个调用者超时，再插入正常请求验证服务还能使用，最后让 Worker 在另外两条请求等待期间抛出异常。两种失败都发生在一次启动内。

## 对一个任务做两次限时等待

[复现实验](../../../../../examples/vllm/overlap/failure.py)让异步任务消费 `engine.generate` 的输出。等前端发送请求、生成器已经在等输出后，依次执行以下两种等待。为固定交错，两次都把等待时间设为零，外层分别捕获 `TimeoutError`。这是对任务传播关系的试验，实际服务的时限要另行设定。

```python
await asyncio.wait_for(asyncio.shield(task), timeout=0)
await asyncio.wait_for(task, timeout=0)
```

第一次等待的直接对象是 `shield` 返回的外层等待对象。取消传到这里就停下了，原任务有强引用保留，仍可继续。第二次等待直接针对原任务，超时会请求取消该任务，并等待取消过程结束。[Python 的等待语义](https://docs.python.org/3/library/asyncio-task.html#asyncio.wait_for)允许清理占用额外时间。超时值限制的是愿意等待正常完成的时间，不能拿它当成进程必然在某一时刻退出的保证。

[前端记录](../../../../../examples/vllm/results/overlap/failure/front.txt)保留了每次超时之后的两个独立观察。

| 前端事件 | 原任务的 `cancelled()` | 请求登记 |
|---|---|---|
| 3，带保护的等待超时 | 假 | 仍有 short |
| 4，发出撤销返回 | 任务还在清理 | 已移除 |
| 5，直接等待超时 | 真 | 空 |

带保护的等待本来可以由另一个消费者接续，或由同一个调用者稍后再取。这也要求服务明确规定谁负责保留任务和最终回收资源。把所有生成都包进 `shield`，又在响应超时后丢掉任务的管理信息，可能让没人需要的请求长期占用容量。

## 取消怎样穿过生成器

沿 [AsyncLLM.generate](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L818-L868) 看当时的暂停位置。生成器已经从 `add_request` 得到本次请求的收集器 `q`，正在等 `q.get()`。取消打断这次等待，处理 `CancelledError` 的分支发现 `q` 已存在，于是按内部编号执行 [abort](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L1002-L1015)，最后重新抛出取消。这就是上表中撤销事件夹在两次超时之间的原因。

前端先移除登记，再向核心发送消息。事件 4 表示发送调用已经返回。它并不等待“所有设备访问均已结束”的回执。去[核心记录](../../../../../examples/vllm/results/overlap/failure/core.txt)查同一个 `uid`，本次 short 的 16 行甚至已经进入执行。等到 healthy 的提示提交时，short 的决定仍在队列里。

若在提交前就取消一个从未开始执行的任务，自然不会得到这条路径。即使任务已经开始，若仍停在 `await add_request(...)`、局部变量 `q` 尚未赋值，也不能借用这一段的结论声称生成器一定发出了撤销。诊断那种交错还需追查请求登记与发送分别完成到了哪里。

## 引擎是否还能工作，要观察另一个请求

紧接着的 healthy 先交付 6602，再交付 11，正常结束。前端没有重建引擎，核心进程也没换。由此可以确定，这次取消没有让后续的正常生成失去服务。

等待结果的地方远不止一个。若等待发生在执行器内部，前端并没有给某一个生成任务调用 `cancel`。接下来用[执行器的响应队列](./deadline.md)看另一类时限为何需要从发送时刻开始算。
