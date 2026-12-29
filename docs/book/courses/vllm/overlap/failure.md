---
description: 在独立核心进程的第二批前向入口注入异常，沿 Future、核心终止帧和异步结果收集器恢复两端的因果关系。
keywords: vLLM、Worker、EngineCoreProc、ENGINE_CORE_DEAD、EngineDeadError
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Death from './Death.vue'
</script>

# 一次 Worker 异常如何唤醒所有等待结果的请求

如果只给失败的那一批设置一个异常，等待前一批的请求会怎样？

在一条连续运行的推理流水线里，第二批调用失败时，第一批可能已经选好了词元，却还没有人把结果交给调度器。负责确认它的核心循环一旦终止，前端再等多久都不会等到原本那条正常输出。此时必须有一种通知，能够到达所有依赖这个核心的等待者。

## 让错误发生在两批之间

[实验](../../../../../examples/vllm/overlap/failure.py)新建一个本地 `AsyncLLM`，只在它创建的核心子进程里给 Worker 的 `execute_model` 加一个临时入口。两条合成请求 faultA、faultB 各要生成八项。带有这组请求的第二次前向调用在真正执行之前抛出一个有明确标记的 `RuntimeError`。这模拟的是 Worker 的 Python 调用失败，设备本身没有出错。

为了让前端的两条订阅都进入观察范围，注入前至多等五秒钟，检查前端在发送两条请求后留下的就绪标记。这个标记只能说明两次发送和前端登记已经发生。哪些请求已到核心、真正参加了哪一批，要另查[核心记录](../../../../../examples/vllm/results/overlap/failure/core.txt)。

- 核心事件 8、9 先后登记两条内部编号。事件 10 中两份 16 行提示一起进入 Worker。
- 事件 11 的 `batch` 给两条请求各安排一行，`pending` 里仍有一份决定，包含两条请求各自的 16 行提示。
- 事件 12 才抛出异常。到这里可以确定第一批仍在等待核心取回，不能从 `pending` 推断其设备工作是否已经完成。

<Death />

## 异常如何越过 Future 和进程边界

执行器以 `non_block=True` 调用 Worker。在本次 [UniProcExecutor](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/uniproc_executor.py#L76-L111) 中，`collective_rpc` 捕获 Worker 异常，放入一个已经完成的 Future。紧接着 `execute_model` 检查 `done()`，对于已完成的 Future 当场调用 `result()`。于是原异常从本次执行器调用直接抛出。它甚至来不及变成第二个正常排队的条目。

异常继续到达 [EngineCoreProc 的外层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L1796-L1823)。核心已经完成初始化，因而走到 `_send_engine_dead`。这个路径会[把特殊标记送入输出队列](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2185-L2198)，等待发送线程，随后重新抛出原异常，并在清理分支关闭资源。[输出线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2441-L2451)把 `ENGINE_CORE_DEAD` 直接发给前端。这个消息没有两条请求各自的预测序列。

前端收到的也不会是远端 Python 异常对象的原样拷贝。它收到的是“该核心不能继续服务”的信号。定位本次失败发生在哪个 Worker 方法，仍需查核心侧记录或原始异常栈。

## 一份终止通知如何到达两条生成器

跨过进程边界以后，仍有三个不同的等待点。

1. [套接字接收任务](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L1270-L1289)取到消息，在解码正常输出包之前调用 [validate_alive](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L630-L635)。它识别单帧终止标记，把 `engine_dead` 置真并抛出 `EngineDeadError`。
2. 负责收消息的任务把这个异常放进[前端公共输出队列](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L1318-L1339)。`get_output_async` 取走后再次抛出，正在等待整批输出的 [output_handler](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L985-L1000) 才能感知失败。
3. [propagate_error](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L631-L636) 遍历仍登记的请求，把异常放进各自的收集器。[收集器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L71-L106)设置就绪事件，读取时抛出异常。两条正在等自己结果的生成器各自结束等待。

这最后一次分发不可省。若只把异常留在公共队列里，首先醒来的是读批次的任务，两个等待各自词元的协程仍然没有收到自己的通知。

[前端记录](../../../../../examples/vllm/results/overlap/failure/front.txt)的事件 15 明确经过了终止帧分支，事件 16 的登记表包含两个内部编号，17 和 18 分别记录了两次 `EngineDeadError`。这个顺序有助于排除另一种解释。客户端还会[监视本地核心进程的存活](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L869-L895)，如果进程突然消失，清理也能导致前端发现失败。本次两位调用者拿到异常时，核心进程仍存活，观测到的是主动发送的终止帧。

给请求返回错误解决了“等待者能否结束”的问题。进程、订阅和可服务性还各有一段[后续生命周期](./shutdown.md)。
