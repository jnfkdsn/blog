---
description: 沿启动顺序区分模型、调度与缓存配置，找到平台、客户端和执行器的选择位置。
keywords: VllmConfig、EngineArgs、UniProcExecutor、Worker、模型预热、enforce_eager
updated: 2026-12-29
pageClass: compact-tables
---

# 从 EngineArgs 到可接收请求的引擎

在第一条提示到来之前，引擎已经做过模型计算。它还不知道用户会写什么，却必须知道一次可能处理多少输入，最大的中间结果有多大，最后能给用户留下多少保存历史的空间。

第 1 章的那条请求很短。如果只看它实际用到的两块缓存，很难解释为什么 `LLM(...)` 的构造过程需要这么多信息。现在把同一份[运行记录](../../../../../examples/vllm/results/entry/single/front.txt)读回到事件 0–9。

## 从输入参数读出三种不同的上限

`LLMEngine.from_engine_args` 接收便于调用者填写的 `EngineArgs`。[`create_engine_config`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/engine/arg_utils.py#L2340) 读取模型配置，结合平台、执行方式和参数约束，组装出各组件使用的 `VllmConfig`。同样是一个长度，放进不同配置里会改变不同的判断。

| 本次填写 | 限制谁 | 先检查什么 |
|---|---|---|
| `max_model_len=192` | 一条序列可使用的上下文 | 一个已有 180 项的提示还剩多少生成空间 |
| `max_num_batched_tokens=192` | 调度器一轮可安排的 token 数 | 几份提示能否在同一轮完成预填充 |
| `max_num_seqs=4` | 一轮内可安排的序列数量上限 | 还有计算预算时能否再同时安排一条序列 |

例如两条各长 120 的新提示，各自均未达到上下文上限。在没有命中缓存时，它们需要 240 行预填充。单轮预算只有 192。即使显存十分充裕，也必须有一部分留到以后。反过来，五条各只需新增一个词元的短序列，合计只需五行，仍受序列数上限约束。这里能判断哪些安排不可能，具体先安排谁留到调度器一章。

## 平台、进程和执行器是三次选择

[平台探测](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/platforms/__init__.py#L305-L321)决定本次采用哪套设备实现。运行在 NVIDIA GPU 上，模型装载、可用的注意力后端、显存查询都要用到 CUDA 平台的信息。模型中的注意力究竟采用哪个后端，还要结合头维度和数据类型等条件判断。

[前端构造](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L192-L216)决定核心是否另起进程。本次在首次导入前设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，实际客户端为 `InprocClient`。稍后换成跨进程客户端，前端调用方法仍然可以是同步的。

[执行器工厂](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/abstract.py#L67-L94)则处理核心怎样调用执行模型的 Worker。这里选到 `UniProcExecutor`。[它的初始化](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/uniproc_executor.py#L43-L66)先构造 Worker，初始化设备，再装载模型。即使以后把整个核心移到另一个进程，此处也可以继续只用一个 Worker。

这些选择还会相互约束。以 `async_scheduling` 为例，省略参数时，[配置解析](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L1969-L2021)会考虑执行器的支持情况和其他功能。要回答这一次调度是否异步，先看解析后的值，再看核心实例化了哪种调度器。`enforce_eager=True` 控制的是[编译和图执行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L2075)。后面的四组实验会在相同 eager 设置下看到两种调度器。

## 为什么要先装载模型，再确定页池

[核心初始化](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L162-L224)先取得可以执行模型的执行器，再向它查询各层需要的缓存规格。注意力层的类型和本设备持有的 KV 头数决定了要为每个位置分配多少字节。权重已经常驻以后，启动程序还能观察运行模型会暂时占用多少空间。

[采集 Worker 事件的程序](../../../../../examples/vllm/entry/probe.py)标出了观察位置。按函数返回的先后顺序，可以读出以下过程。

1. `init_device` 初始化设备和通信环境，记录开始时的可用显存。这个基准点很重要，机器上可能早已有别的使用者。
2. `load_model` 完成模型构造和权重装载。检查的是实际类 `Qwen3ForCausalLM`，随后还会核对其中一个参数。
3. `determine_available_memory` 内部调用 `profile_run`。用合成输入走模型路径，显式指定 KV 预算时也能看到这个调用。
4. `initialize_from_config` 根据缓存计划建立设备侧所需的缓存。`compile_or_warm_up_model` 完成相应执行路径的准备。此次关闭了图编译与图重放，函数名中的 `compile` 不说明实际生成过何种编译产物。
5. 核心按最终计划建立调度状态，前端取得可以使用的客户端。记录中的 `ready` 是采集程序在构造后读取的快照。

这也给出了查错的顺序。若权重装载就失败，调小缓存页池无法改变那一刻的权重大小。若装载成功而预热峰值过高，应该先检查最大输入和工作区。若池已建立却容不下一条允许的最长请求，才要把上下文上限、每块容量与最终可分配块数放到一起计算。
