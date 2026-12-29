---
description: 在等待、已提交、已结束三个时刻撤销，沿内部编号辨认旧结果，再用真实写入地址追踪九页复用。
keywords: vLLM、取消、请求编号、同名重试、KV Cache
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Reuse from './Reuse.vue'
</script>

# 请求撤销后，旧批怎样与同名重试隔离

用户把一次续写叫作 `same`，很快取消，又用同一个名字提交了另一份提示。前端看到相同的名字，Runner 两次都把请求放到槽 3。稍后旧批带回 6602。应当根据什么决定它的去向？

在[取消记录](../../../../../examples/vllm/results/overlap/cancel.txt)里，从三条 `add` 事件开始读。为方便讨论，采集器给它们取了 `waiting`、`old`、`retry` 三个别名。三次 `external` 都是 `same`，每次 vLLM 分配的 `uid` 却不同。别名只用于把日志里的内部编号换成短名字，实际选择接收者的仍然是引擎。

## 先撤去接收者，再让核心停止请求

本地 [LLMEngine.abort_request](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L242-L247) 先调用前端的 [abort_requests](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L637-L694)，从外部名称找到内部编号，移除登记，把要撤销的内部编号传给核心。若此刻有多个同名请求同时登记，以外部名称撤销会命中这一组。需要精确到一次调用时，应当保留对应的内部身份。这里每次都先撤旧、再重提。

| 撤销发生时 | 前端和调度器 | 后续运行 |
|---|---|---|
| `waiting` 还未被安排 | 从等待集合与接收表中移除 | ① 携带结束通知，没有它的输入行 |
| `old` 已提交 ① | 前端退订，核心归还一页，① 仍待确认 | ② 移除旧槽映射，给 `retry` 分配同一个槽 |
| `retry` 完整结束并清理后 | 名称已经查不到接收者 | 没有新增工作或第二次终止输出 |

最容易查错的是中间一行。事件 8 撤销后，`subscriptions` 和 `requests` 都为空，`slots` 仍含 `old`，批次队列还有 ①。事件 14 确认 ① 时，`slots` 已经变成 `retry`。如果此时从槽号反查接收者，6602 就会串到新请求。

实际[确认循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2705-L2740)遍历原决定里的内部编号。旧请求已经查不到，或仍为传输留下对象但已标记结束，都直接跳过。于是 `sampled` 里有旧结果，`sent` 却没有。新请求依次收到自己的 882、11、304。

## 跨进程撤销为何走两条队列

[第 4 章](../entry/abort.md)还有另一种交错。前端已经不再等待，核心可能先确认了旧结果，撤销消息才抵达。这时核心可能发出一份结果，前端也必须认得它属于已经退订的内部编号。只检查核心处有没有 `sent` 还不能判断调用者是否收到它。

当撤销在模型执行期间到达，[核心输入线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2396-L2406)把它放进快速处理撤销的队列，同时保留在普通输入队列。前一条路使核心能够在[更新本批前](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L843-L854)先处理已到的撤销。后一条路保护消息顺序。

设 ADD 已经排在普通输入队列里，核心还没登记这条请求。这时快速撤销先被处理，核心找不到它。如果到此为止，稍后 ADD 生效，系统中就会多出一条无人等待的请求。把撤销也留在普通队列里，按 ADD、ABORT 的次序再处理一次，就能把它清掉。反过来，第一次撤销已成功时，调度器[跳过缺失或已结束的请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3508-L3539)，允许第二次到达。

## 三种迟到结果为什么要分别处理

把最近三份记录中的确认点并排看，关键差别发生在采样结果返回之前。

| 发生过的事 | 旧结果到达时的责任 |
|---|---|
| 容量抢占，仍要接续 | 原来的预测位置仍待填写。接收旧结果一次，保留重置后的进度 |
| 强制重置，允许立即重算 | 请求还在，预测责任已经转给重算批。旧批只结清在途份额 |
| 取消后同名重提 | 原来的内部请求已经结束。新请求没有义务接收它的任何结果 |

“这项输出属于谁”和“谁还负责这个预测位置”是两次独立判断。只核对内部编号，分不开同一请求重置前后的两批。只问是否被抢占，又会漏掉需要继续交付的第一种情况。两次判断都正确以后，还有一个与编号无关的问题。

## 连物理页也复用，旧结果还会串过来吗

上一个实验只复用了请求槽。两批第一行实际写入的 KV 槽号分别为 16 和 32，位于不同物理页。要检验更强的情形，把两份提示各加长到 144 行，关闭前缀缓存，继续用 17 张可分配页。一次要 9 页，两批若同时占有独立的物理页就需要 18 页。

[加长后的记录](../../../../../examples/vllm/results/overlap/reuse.txt)中，第二批的前向已提交，第一批还没有得到主机确认。由 `writes` 每 16 行取首地址、除以 16，得到下面的页表。

<Reuse />

所有九张页都重复出现了。因为这次关闭了前缀缓存，[单类管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L723-L752)按尾页在前的顺序交还页，[块池](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L833-L872)把不用保留缓存内容的页放回空闲队列前端。新批重新取得这些页，按自己的逻辑位置写入。它与清理完成以后再次单独提交的对照都生成了 `[198, 220, 16]`。被取消的旧批选出的 785 没有交付。

这个实验验证了同名、同槽、同页同时出现时的结果归属。主机还没确认旧批，只能说明结果没经过确认循环，不能据此断言设备仍在写旧页。若真的还有写入，内存安全靠的是下一篇要分析的[最后一次使用与下一次写入之间的顺序](./fence.md)。
