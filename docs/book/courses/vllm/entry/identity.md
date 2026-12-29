---
description: 拆开一次 n=2 采样，沿外部编号、内部父编号和两个子请求追踪按序聚合与结束判断。
keywords: 父子请求、request_id、external_req_id、ParentRequest、并行采样、FINAL_ONLY
updated: 2026-12-29
pageClass: compact-tables
---

# 一次请求生成多份结果，父子编号怎样对应

一次提交和一条可调度序列并非总是一一对应。假设想让模型为 `Once upon a` 写两个不同的开头。我们可以只提交一次提示，在采样参数中设置 `n=2`。实际能否生成不同文字取决于分布与抽样结果。即使两份续写碰巧相同，调用者也应收到两份。

[本次实验](../../../../../examples/vllm/entry/capture.py)采用温度 0.7、种子 17，每份最多生成两项。为便于观察聚合过程，明确要求 `FINAL_ONLY`。在 `python3 read.py 3` 输出的开头，两份结果正好都是 `[882,11]`，即 `' time,'`。从文字内容无法辨认它们。

## 外部名字和内部请求号各有什么用

阅读[前端登记代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L318-L349)。在拆分之前，[`assign_request_id`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/input_processor.py#L376-L393)先把调用者的名字保留为 `external_req_id`，默认在名字后面加一段随机后缀，生成内部号。上层以后仍按原名接收结果。引擎内需要知道这是使用同一个名字的哪一次提交。

| 本次记录中的值 | 如何取得 | 谁使用 |
|---|---|---|
| `pair` | 调用者传给 `add_request` 的名字 | 最终返回的 `RequestOutput.request_id` |
| `pair-90a21bd3` | 本次 `add_request` 返回的内部号 | 前端的 `ParentRequest` |
| `0_pair-90a21bd3` | 子序号 0 与内部父编号组合 | 核心中的第一条序列 |
| `1_pair-90a21bd3` | 子序号 1 与内部父编号组合 | 核心中的第二条序列 |

随机后缀每次可能变化。表里的父编号没有作为第三条需要执行的序列进入核心。`n=1` 时也不需要创建这层父对象。

## 为什么每个子请求又设置 n=1

[`ParentRequest.get_child_info`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/parallel_sampling.py#L55-L104)按序号准备子请求的参数。每个子请求只承担一条续写，采样数设为 1。若指定了种子，两个子请求分别使用原种子加 0、加 1。本次可以在[事件 29、31](../../../../../examples/vllm/results/entry/single/front.txt)读到 17 和 18。种子不同可以改变随机数序列，不能要求每一步选出的编号都不同。

调度器可以分别处理这两条序列。首轮它们的提示相同，以后的选择可能分开，其中一条也可能先遇到停止条件。只要请求还没有全部结束，前端就需要保留尚未结束的子请求编号。

## 第一次返回空列表时工作进行到了哪里

这次同进程同步实验没有提前安排下一批。看原始记录的 `i=34` 到 `41`。两条子请求各安排 3 行，模型输入中有两份 `[12522,5193,264]`，取分行是 2 和 5。核心返回包里各有一个 882。此时调用 `LLMEngine.step()` 却得到了 `[]`。

这里可以把范围缩得很小。两份结果都在包里，说明前向和采样已经发生。检查[前端构造输出的条件](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L379-L408)，会看到 `FINAL_ONLY` 在序列尚未结束时提前返回。这一次没有可交付的对象。

第二轮每条序列都达到长度上限。[父对象](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/parallel_sampling.py#L110-L138)把已结束的子请求从未完成集合移除，按 `CompletionOutput.index` 把最终结果放进相应位置。只有集合变空，才能把整份列表交出去。若第二个子请求先完成，它仍然应当占下标 1。按到达先后直接追加，会在这样的情况下悄悄交换结果。

## 取消操作也必须说明用哪一种编号

已知内部子编号时可以精确定位一条序列。按外部名字撤销时，[输出处理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L637-L701)需要查外部名到内部号的映射，并处理仍在生成的子请求。一个外部名字可能对应多个内部编号。即使每次都生成了不同的随机后缀，用同一个外部名撤销仍可能影响多次提交。

这就是为什么要记录 `add_request` 返回的内部号，不能用可重复的名字或最终文字代替。下一篇把前端和核心分开以后，两个进程也只能用约定好的消息与编号确认双方正在说同一件事。
