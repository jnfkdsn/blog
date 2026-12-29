---
description: 沿后台收包任务、请求级收集器和异步消费者，解释慢读时四次核心输出为何只得到两次 yield。
keywords: 流式输出、AsyncMPClient、RequestOutputCollector、asyncio.Event、DELTA、CUMULATIVE、慢消费者
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Collector from './Collector.vue'
</script>

# AsyncLLM 如何把一批输出交给各自的异步生成器

如果服务端每生成一个词元，都要先等接收它的客户端读完，下一位用户也可能被迫等待。一批输出里可以同时有许多人的结果，它们不该由其中一位用户的读取速度决定先交给谁。

vLLM 在异步前端把工作分成两部分。后台任务持续从核心取结果，按请求号分发。每个调用者再从自己的收集器取结果。两边的速度可以不同。区别在于生产者领先时，已经到达的内容该怎样保存。

## 一次迭代在等哪条请求

[普通异步生成](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L819-L858)可以简化成下面的代码。这里省略异常和取消处理，`q` 是一次提交对应的收集器。

```python
q = await engine.add_request(request_id, prompt, params)
while True:
    out = q.get_nowait() or await q.get()
    yield out
    if out.finished:
        break
```

调用 `engine.generate(...)` 先得到异步生成器。开始迭代，才执行其中的请求提交。`add_request` 在[登记输出状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L613-L633)之后向核心发送请求。即使首项很快回来，也已有地方接收。

另一边，[后台处理任务](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L923-L975)调用 `get_output_async`。它拿到的包里可能既有 A，也有 B。`OutputProcessor` 按核心返回的内部编号查找请求状态，完成反分词和停止判断，把各自的结果放进相应的收集器。A 的生成器被唤醒以后，只需看 A 的结果。它不负责从公共连接上读取消息再把 B 送回去。

## 收集器为何只保留一份待取对象

读 [`RequestOutputCollector`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L55-L112) 会看到一个 `output` 字段和一个 `asyncio.Event`。普通生成时如果还没有待取结果，第一次 `put` 存入对象、设置事件。`get` 取出对象后清空字段并复位事件。事件只需表达“现在有东西可取”。实际有几项内容由对象自己记录。

如果对象还没被取走，下一份结果就来了，[`RequestOutput.add`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/outputs.py#L215-L262)按续写序号找到对应部分。接下来如何合并，取决于每份结果原来承诺了什么。

| 返回方式 | 同一条续写先到 `a` 再到 `b` | 消费者还没取走 `a` 时 |
|---|---|---|
| `DELTA` | 两份各含新增部分 | 按顺序拼接为 `ab` |
| `CUMULATIVE` | 第二份自身已经是 `ab` | 保留同一序号的最新快照 `ab` |
| `FINAL_ONLY` | 上游保留中间状态 | 等完整结果构造好再交付 |

如果两条续写序号不同，即使都属于一个父请求，它们也不能直接拼接。前面为了区分两份相同文字而保留的 `index`，在这里继续起作用。

## 慢消费者实际拿到什么

[异步实验](../../../../../examples/vllm/entry/streaming.py)先让 `Once upon a` 续写三项。用增量方式读取，三次分别得到 `' time'`、`','` 和 `' in'`。改为累计方式，第三次直接得到 `' time, in'`。再做一次四项续写，第一次读取后让消费协程休眠 0.4 秒。`asyncio.sleep` 会让出事件循环，后台任务仍可继续收包。

这次[前端事件 27–35](../../../../../examples/vllm/results/entry/stream/front.txt)中有四个 `received`，只有两个 `yield`。首项取走后，编号 11、304 和 264 先后进入前端，最后合并成一次交付的 `', in a'`，并且带有结束标志。

<Collector />

这种合并保留了最终内容，却没有保留逐个词元对客户端可见的时间。若只记录两次 `yield` 的间隔，里面还包含应用主动暂停的时间，无法还原核心产生四项的间隔。若关心面向用户的停顿，客户端的接收时刻又恰恰值得测量。先明确需要的是哪一条时间线。

`output` 只有一个字段也不意味着内存有固定上限。未消费的增量可能持续增长，其他位置还有套接字缓冲和待处理的包。让出事件循环、长时间占住事件循环以及完全断开连接，是三种不同情况。下一篇先看即使消费很快，也必须暂时保留一部分文字的情况。
