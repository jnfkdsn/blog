---
description: 从一条带 129 项历史却只算一行的请求，分清提示长度、预填充长度、已知长度与设备计算进度。
keywords: Model Runner V2、RequestState、prompt_len、prefill_len、total_len、num_computed_tokens
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import StateTimeline from './StateTimeline.vue'
</script>

# 请求恢复时，Model Runner V2 要重建哪些状态

[第 9 章的 Q](../schedule/resume.md) 被抢占后，调度器发来 129 个已知编号，却只安排一行计算。那一行要读第几个编号、写到哪张页上？要从这份决定还原模型的输入，先得知道执行端保留了什么。

## 从调度决定到模型输入，谁持有请求状态

在本章的单卡配置中，`EngineCore` 把决定交给执行器 [`UniProcExecutor`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/uniproc_executor.py#L105-L137)。它把调用派给同一进程内的 [Worker](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu_worker.py#L1566-L1587)。Worker 管理设备，调用自己持有的模型运行器 [`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1918-L1945)。把请求组织成张量、运行前向与采样的代码就在这里。这套实现称为 Model Runner V2，既有主机上的组织代码，也有设备上的计算。

跟着 Q 的内部请求号找，会在三处见到它。

| 谁在查 Q | 保存的对象 | Q 遭到抢占时 |
|---|---|---|
| 前端 `OutputProcessor` | [`engine/output_processor.py`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L185-L241) 中的 `RequestState`，每条请求一份 | 保留已收到的输出编号。开启文本解码时还保留反分词进度 |
| 核心的调度器 | `Request`，保存已知词元和调度进度 | 将 Q 放回等待队列，恢复时重新查可用前缀 |
| Worker 内的模型运行器 | [`worker/gpu/states.py`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/states.py#L9-L79) 中的 `RequestState`，多条请求共用 | 收到移除通知后可以交还槽位，恢复时再登记 |

本次 `pressure` 实验关闭了文本解码，前端只需累计编号。两个 `RequestState` 的构造参数也不同。前端传入请求号、返回方式和反分词器，[模型运行器创建表时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L314-L329)传入最大请求数、最大长度和设备。于是 Q 可以在前端保持同一份输出记录，中途却两次进入模型运行器，分别使用不同的槽位。

下面先看跨轮保留的状态怎样决定本轮的 `InputBatch`。接着沿这个批次追到模型前向和采样，最后按请求号分配输出。贯穿这条路径的一个区别是，**已经知道一个词元的编号，和已经有了它在各层可读的键和值，是两件事。**

## 模型运行器怎样用状态槽跨轮查找请求

模型参数由请求共享。要在一轮结束后找回每条请求的输入与进度，模型运行器维护内部请求号与整数槽之间的[双向索引](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/states.py#L28-L79)。槽位在本次驻留期间固定。凭它可以查长度数组、词元表中的一行和上次采样的编号。块表和采样器也使用相同的槽号。

以页池受压的[单卡实测](../../../../../examples/vllm/results/runner/pressure.txt)为例。模型运行器最多同时容纳四条请求。P、Q 先后登记，从空闲数组末端取走 3 和 2。模型第一次处理 Q 的 64 行时，Q 在这批排第一，读的仍是槽 2。第二次 Q 排在 P 后面，依然读槽 2。两次计算之间，Q 的第 65 项编号早已在表里，前 64 项的键和值刚刚写完。

<StateTimeline />

## 四种长度怎样决定下一行输入

下表在准备本轮输入后、执行前向之前读取。逻辑位置从 0 开始。这里没有草稿和在途的其他批次。

| Q 在哪一轮 | 用户提示长度 | 本次驻留的预填充长度 | 已知总长度 | 已计算长度 | 本轮位置 |
|---|---:|---:|---:|---:|---|
| 第 1 轮 | 128 | 128 | 128 | 0 | 0–63 |
| 第 2 轮 | 128 | 128 | 128 | 64 | 64–127 |
| 第 5 轮 | 128 | 129 | 129 | 128 | 128 |
| 第 6 轮 | 128 | 129 | 130 | 129 | 129 |

`prompt_len` 保留用户提示的边界。第 2 轮末尾生成的 198 计入输出。即使要重建它的 KV，也不能把它算成用户提交的第 129 项。例如请求提示词分数时，这一项已经在评分范围之外。

`prefill_len` 是这次登记时交给模型运行器的整段已知编号的长度。抢占前这段全是提示，恢复时还包括 198。它固定了这次驻留期间要从已给序列读到哪里。`total_len` 随新输出增长。第 5 轮又生成了 220，所以第 6 轮能读到 130 个已知编号，只有前 129 项已经经过模型。

最后一列长度 `num_computed_tokens` 决定本轮从哪里开始。第 5 轮重新取得前八页的引用，从位置 128 开始读。假如只命中七页，起点就会退到 112，已知的 129 项不变，要先把剩余 17 项算完。若误用用户提示长度作结束边界，恢复时恰好漏掉的就是已经交给调用者的那一项。

## 状态槽、批内序号与 KV 地址为什么分别存在

第 5 轮 Q 排在第 0 个，使用状态槽 3，输入矩阵只有第 0 行。那一行的逻辑位置 128 落在 Q 的第九个逻辑块。表中存的物理页号为 13，页长 16，键和值写到 `13 × 16 + 0 = 208`。这几个数字可以各自改变。把一条请求排到 Q 前面，Q 的输入行会后移，已经保存的历史没有搬家。让另一条请求取得刚释放的槽 3，也不能因此让它读取 Q 的历史。

这就是模型运行器把信息分成两层的理由。跨轮要保存的是按请求查到的状态。本轮参加计算的请求、每条的行数和次序随时会变，临时生成 [InputBatch](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L43-L105)。下一节追踪一次释放和重新登记，看看这两层之间的关系如何重新建立。
