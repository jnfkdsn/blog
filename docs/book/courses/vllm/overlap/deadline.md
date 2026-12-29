---
description: 用实际 MultiprocExecutor 方法和受控时钟检验迟到回复、剩余等待预算和零时限出队。
keywords: vLLM、MultiprocExecutor、collective_rpc、FutureWrapper、RPC 超时
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Deadline from './Deadline.vue'
</script>

# 执行器如何在多个响应队列之间共用一个截止时刻

假定核心让两个 Worker 执行同一次调用，愿意等五秒钟。如果等第一个响应已经用了四秒，再给第二个响应五秒，最后一个响应到来时可能已经过了九秒。若第二个队列还夹着上次调用迟到的消息，每取一条就重新计时，偏差会更大。

这次把研究对象换到 [MultiprocExecutor](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/multiproc_executor.py#L470-L524)。上一节的前端和核心已经是两个进程，核心内部仍只用一个本地 Worker，没有走这套多进程执行器。这里直接调用 vLLM 安装包中的 `collective_rpc`，用两个可控消息队列代替实际 Worker 的回复，把与时钟有关的代码单独拿出来验证。

## 时限在提交时确定

令单调时钟在发出调用前读到 $t_0$，等待预算为 $T$。执行器保存绝对截止时刻 $d=t_0+T$。以后每次准备阻塞取消息，重新读取时钟 $t$，给队列的等待上限为

$$
 \Delta(t)=\max(0,d-t).
$$

它有两个直接后果。即使调用者很晚才来取异步结果，之前过去的时间也算在内。某一个响应队列花掉的时间还会减少其他队列的额度。单调时钟只需要在本地比较时间差，不要求不同机器的日历时钟彼此精确对齐。

本版还给每次调用分配递增的 `call_id`。假设上一次调用 10 已经超时，它的回复却还在路上。当前调用 11 从同一个响应队列取到编号 10，[阻塞取回路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/multiproc_executor.py#L552-L580)会跳过它，再按调用 11 原来的截止时刻重新计算剩余额度。否则一条格式正确的旧回复就可能被交给错误的调用。

<Deadline />

## 等待上限为零仍有两种结果

在[实验程序](../../../../../examples/vllm/overlap/boundaries.py)中，读取时钟的四个值依次是 100、101、104、106，预算为 5。第一次读得到截止时刻 105。后面三次出队分别收到上限 4、1、0。第二次出队恰好带回旧调用 10 的结果，于是才有第三次。

[两组记录](../../../../../examples/vllm/results/overlap/boundaries.txt)的时间完全相同。区别只在最后一个替身队列。它若能立即取到本次的 `right`，就与第一个响应 `left` 合在一起返回。若报告此刻无回复，执行器把底层超时改写成带有方法名的 `TimeoutError`。上限为零表示不再给出正的等待预算。这里的实现允许队列尝试立即取走已经就绪的东西，并没有在每次读时钟后直接裁决整次调用失败。

这项实验的结论只到队列接口为止。真实队列何时发布消息、轮询开销多大、进程有没有卡住，都没有用这四个时刻测量。

## 取异步结果时还有一层次序

传入 `non_block=True` 时，执行器会返回一个 [FutureWrapper](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/multiproc_executor.py#L89-L136)。先去取较晚提交的 Future，它会依序处理排在前面的 Future。先前的非阻塞轮询还可能已经[收下某些秩的回复](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/executor/multiproc_executor.py#L519-L553)，阻塞取回只需补齐尚缺的部分。每个调用保存的是它自己提交时确定的截止时刻。

因此，给 `future.result(timeout=5)` 传参和给 `collective_rpc` 配置时限也不同。这一版的 `FutureWrapper.result` 直接拒绝非空的 `timeout`。[上游的超时测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/executor/test_multiproc_executor_timeout.py#L12-L160)用测试文件自己的简化类验证等待预算不会变负，还覆盖了先取旧任务的次序。本节则选择阻塞调用，经过安装包里实际的取回函数，但没有启动多个工作进程。要判断一个真实超时接着会影响谁，还要回到调用者，追查异常有没有被局部处理。下一篇观察[异常一直到达核心主循环](./failure.md)的情形。
