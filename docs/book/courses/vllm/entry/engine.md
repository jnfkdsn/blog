---
description: 用同一份提示找到离线入口、前端、EngineCore 和执行器各自保存的状态，再沿一份新增结果回到调用者。
keywords: LLM.generate、LLMEngine、EngineCore、V1、Model Runner V2、推理引擎架构
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import EngineMap from './EngineMap.vue'
</script>

# 一次生成请求经过哪些 vLLM 组件

一个已经训练好的语言模型，输入一段文字，可以给出下一个词元的分数。我们通常向推理引擎提出的要求复杂一些。它得把文字变成模型输入，反复调用模型，在适当的时候停下，最后把续写连同停止原因一起返回。若有十个人同时使用它，这些工作还得各自接续下去。

vLLM 把处理一次请求所需的状态分开保存。要理解整套系统，可以先看只有一位用户时，这些状态已经分布在了哪些地方。

## 从离线接口得到一份完整续写

下面是[第一份程序](../../../../../examples/vllm/entry/first.py)的调用部分。`engine` 是已经装载 Qwen3-1.7B 的 `LLM` 对象。提示以逗号结束，后面没有空格。这里做普通文本续写，直接让模型接着写。

```python
prompt = "The first few days of the week are Monday, Tuesday, Wednesday, Thursday,"
params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
(result,) = engine.generate([prompt], params, use_tqdm=False)
answer = result.outputs[0]
print(list(answer.token_ids), repr(answer.text), answer.finish_reason)
```

[这次运行](../../../../../examples/vllm/results/entry/first.txt)得到 `[6602, 11] ' Friday,' length`。编号 6602 对应的字符串带一个前导空格。模型原本还可能继续写下去，长度上限让生成停在了逗号。这里特意忽略 EOS，方便观察两次选择。平常的对话往往希望模型遇到结束标记就停。

`generate` 可以一次接收多个提示，每份提示还可以要求多份续写。因此从外向内有两层结果。外层的 `RequestOutput` 对应一份提示，内层的 `CompletionOutput` 对应一份续写。上例的两层都只有一个元素。一次返回把生成过程隐藏得很好，调用者看不到模型究竟执行了几次。

## 一次提交和多次执行之间的分工

从[离线入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/llm.py#L466)进入，`LLM` 借助 Renderer 把文字转换为引擎输入，交给 `LLMEngine`。这个前端对象知道请求怎样交给核心，也知道结果怎样交还给调用者。真正反复安排每轮工作的是引擎核心 `EngineCore`。

<EngineMap />

可以沿三个方向读这张图。

**提交。** 前端的 `InputProcessor` 检查参数、输入长度等条件，构造 `EngineCoreRequest`。`OutputProcessor` 先登记这份请求将来怎样接收结果。`EngineCoreClient` 才将它送到核心。核心取得自己的请求对象，调度器从此知道还有工作可做。前端即使已经把输入送出，也不能忘记这位调用者。

**执行。** 调度器从未完成的请求中选出本轮要算的位置，并通过缓存管理器为这些位置安排空间。`SchedulerOutput` 描述这次决定。执行器 `Executor` 将它交给执行模型的 Worker。Worker 内的 Model Runner 把本轮的位置组织成张量，调用模型，取得新词元。核心决定本轮给谁算多少，模型运行器负责在设备上执行这份决定。

**返回。** 调度器收到执行结果，更新各请求的进度和结束状态。核心送回的内容可以短到只有一个请求编号和一项新选择。前端拿这个编号找回已有状态，反分词、组合结果，再按要求决定现在是否交付。一次返回可能结束一条请求，同时让另一条继续。

## 为什么前端和核心都要保存请求

第一次选出 6602 时，三处都要用到这个结果。

| 接下来要做的事 | 需要哪些信息 | 在这条路径上到哪里找 |
|---|---|---|
| 拼出可返回的文字 | 输出过的词元、反分词进度、返回方式 | 前端的 [`RequestState`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L185-L241) |
| 判断还应不应该继续 | 请求长度、已接受的输出、剩余限制 | 核心的 `Request` 和调度器 |
| 执行下一次模型调用 | 新输入编号、所在位置、旧的键和值 | Runner 的 [`RequestState`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/states.py#L9-L79) 和设备上的 KV Cache |

表中两个 `RequestState` 恰好同名。前端为每条请求单独登记一份，模型运行器用一张表管理多条请求。三处各自按照下一项工作选择表示方式。例如设备可以直接保留刚选出的整数，前端则需要保留字符串中还不适合发送的部分。它们之间靠请求编号和位置建立对应。后面会看到，连“这条请求已经结束”也得说明是在哪一处观察的。

## 同一套核心怎样支持在线服务

离线调用的 [`_run_engine`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/common/offline.py#L616) 在还有请求未完成时反复调用 `step()`，收集结束的结果，最后按输入顺序交还。在线服务的客户端随时会来、会走，不能等所有人都完成再答复其中一位。API Server 使用 `AsyncLLM`，将持续到来的结果送到各自的消费者。两种入口都要提交请求、取得核心返回，区别首先出现在谁驱动循环、谁等待结果。

本课固定 [vLLM 0.36.0 的源码](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94)。源码路径中的 `v1` 指引擎架构。Model Runner V2 指执行模型的一套实现，两者在这份运行里同时出现。图中的框表示职责。接下来先把前端和核心放进同一进程，沿一次 `step()` 看清它们实际交换了什么。
