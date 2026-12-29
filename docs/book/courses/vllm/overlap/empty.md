---
description: 把提交、确认和交付分别计数，从两份零行决定中找出清理对象，再解释五项预测为何只返回三次。
keywords: vLLM、零行批次、finished_req_ids、stream_interval、DELTA
updated: 2026-12-29
pageClass: compact-tables
---

# 零行调度、空返回与增量交付的区别

在 [duo](../../../../../examples/vllm/results/overlap/duo.txt) 的第 3 次 `LLMEngine.step()` 调用中，模型新算了零行，用户拿到一个逗号，执行端还移除了一条请求。把这三件事分别写在纸上，就能恢复这次调用里两份决定的去向。

| 本次观察 | 决定 | 请求 |
|---|---|---|
| 新提交的 `counts` 是空字典 | ③ | 没有新输入行 |
| `retired` 带着 B | ③ | 移除 B 的旧状态 |
| 返回编号 11，结束原因是长度 | ② | A 的第二项 |

这里“零行”只针对新决定里的 `total_num_scheduled_tokens`。一份调度决定还包含请求的变化。前一轮刚结束的 B 要通过 `finished_req_ids` 通知执行端，等下一条提示到来才清理也可以，但通知不能丢。

## 维护决定如何改变下一批的状态槽

在非预热的正常执行中，[Runner](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1930-L1957) 先处理结束、释放、新增和更新，再把暂存的块表改动提交到设备。到此才判断总行数是否为零。若为零，会经过连接器的 `no_forward` 路径，以一份执行结果结束本批，无需调用模型或采样器。把零行判断移到函数入口，连同结束通知一起跳过，后面就可能找不到空槽。

看一组清理没有立刻完成的例子。在[同进程自动组](../../../../../examples/vllm/results/entry/local-auto/core.txt)，C 的输出刚确认时 53 张页全可分配，Runner 却还留着 C。队列里确实有一份零行决定，但它是为谁安排的？

- 事件 15–17，决定 ④ 让 Runner 移除 A，此时 C 尚未确认。
- 事件 18，确认的是决定 ③，C 到此才结束。决定 ④ 早已发出，不可能预先带走 C。
- 事件 20–22，决定 ⑤ 同时移除 C、加入 D。槽 2 从 C 换给 D。随后确认的仍是决定 ④。

换成[跨进程同步组](../../../../../examples/vllm/results/entry/mp-sync/core.txt)，独立核心在 D 到来之前已经单独派发零行决定清理了 C。同样的提示和最终文字，槽的持有时间可以不同。

读者工程的 [drain](../../../../../examples/vllm/overlap/capture.py) 刻意在前端不再等待输出后继续驱动本地核心，直到调度器、在途队列与延迟采样都没有待处理工作。这是为了观察清理。日常离线生成按前端的[未完成请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L221-L230)决定何时返回，用户不必为拿到最后一项再等几次空调用。

## 五次确认为什么只有三次交付

把 A 的生成上限设为 5，保持同进程的离线调用、深度二的异步调度以及增量输出模式。只把前端的 `stream_interval` 从 1 改成 3。[原记录](../../../../../examples/vllm/results/overlap/pair.txt)和[修改后](../../../../../examples/vllm/results/overlap/pace.txt)有相同的五次非空确认，返回的分组发生了变化。

| 核心刚确认 | 间隔 1 | 间隔 3 |
|---|---|---|
| 6602 | 6602 | 6602 |
| 11 | 11 | 暂存 |
| 7728 | 7728 | 暂存 |
| 11 | 11 | 11、7728、11 |
| 323，结束 | 323 | 323 |

[前端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L406-L430)单独放行首项，随后用反分词器的输出计数减去已经交付的偏移。这个差达到 3 时，`DELTA` 从上次偏移切到当前位置。结束也会放行剩余部分。若把规则误读为“总数是 3 的倍数就返回”，会预测第三项就能收到第二段。实际到第三项时只积累了两项。

于是，同样是 `step()` 返回空列表，至少有三种查法。先看核心本次是否取回了决定。填充队列时还没取回，[同进程客户端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L437-L444)会把空结果转换成空输出包。取回了就看该批是否有可发布的编号，零行维护和未完成的提示块都可能没有。最后才到前端检查，已经发布的编号是否还在等交付间隔。

把每次调用只记成一条“成功或空”的日志，会同时失去对计算和等待的解释。保留决定号、请求号和交付偏移，就可以把这三个问题分开。
