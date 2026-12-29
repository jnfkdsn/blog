---
description: 对齐前端撤销、调度器释放和 Runner 槽复用，解释两次处理撤销与旧批次迟到时的归属。
keywords: abort_requests、EngineCore、请求取消、迟到结果、请求槽复用、请求重试
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import CloseTrace from './CloseTrace.vue'
</script>

# 取消在途请求后，迟到的结果怎样与重试隔离

一个客户提前结束了连接，立刻又用同一个名字发来新提示。旧请求有些计算已经提交，不能假设它们来得及停下来。假如这时把一项旧结果交给新请求，用户就会看到一段混合了两个提示的续写。

这里存在两个不同的正确性要求。已经撤销的请求不能再向后续调用交付结果。为它保留的页和槽也要在各自允许的时候交还。前一个要求涉及身份，后一个还涉及哪些操作仍在使用这些资源。

## 首先停止前端交付

先把网络移开。下面的代码只想取一项，随后明确关闭异步生成器。`break` 退出当前循环，代码用 `finally` 确定何时执行清理。

```python
gen = engine.generate(prompt, params, request_id="same")
try:
    async for out in gen:
        print(out.outputs[0].text)
        break
finally:
    await gen.aclose()
```

在[直接调用的记录](../../../../../examples/vllm/results/entry/stream/front.txt)里，事件 5 交付 `' Friday'`。事件 6、7 向核心发送 `same-849d4c2a` 的撤销并返回。事件 8 前端查询的未完成数已经是 0。再次提交 `same`，内部号变为 `same-9d191b14`，最后得到 `' time, in'`。

[异步引擎](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L1002-L1012)先让[输出处理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L637-L701)移除相应的请求状态，再将需要撤销的内部号发给核心。此后即使有一份旧输出已发往前端，[查找状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L799)时也找不到旧收件人。使用外部名撤销时可能涉及这个名字下的多条活动请求。这里的生成器持有本次提交的内部号，清理时可以精确地指向自己。

前端未完成数归零，只回答本地还有哪些请求等待交付。发送操作返回时没有等待调度器出具释放证明。

## 一条撤销消息为什么可以处理两次

回到上一节的两次 HTTP 请求。第一次的内部号末尾为 `ba0992ee`，第二次为 `a919cbd6`。实验在第一次撤销的发送调用返回后才重试。换到[核心记录](../../../../../examples/vllm/results/entry/stream/core.txt)，第一次的编号在事件 117 和 119 各被撤销了一次。前端只发了一次。

看[核心接收消息的代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2398-L2406)。撤销既被放进一个单独的队列，也保留在按输入顺序处理的队列中。两处各自解决一种时序问题。

- **请求已经在执行。** 核心在等待一批结果时收到了撤销。如果一定要等到下次处理普通输入，当前这批结果可能已经被接受。核心可以在[更新调度器之前](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L845-L857)先处理撤销，及时阻止这次更新。
- **添加请求的消息还在排队。** 如果只走快捷路径，核心处理撤销时可能还查不到对应请求。稍后读到添加消息，请求又会开始执行。保留普通队列里的撤销，能让它在前面的添加消息之后[再得到处理](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L2058-L2072)。

这要求撤销能安全重复。对已经结束或已经移除的编号，[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3505-L3546)不会再次交还同一份资源。事件 119 前后，空闲块数都为 53。

还有一种更难靠观察文字发现的情况。假设撤销恰好赶上最后一批，按正常流程请求也会在这一轮结束。两条路径最后都没有下一轮工作，怎样检查究竟是谁先结束了请求？

上游有一份[针对最后一步的回归测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/engine/test_abort_final_step.py#L145-L164)。它让只生成一项的请求停在执行期间，发出撤销，再放行执行。测试把观察位置放在接收结束状态的 KV 连接器上。若核心抢先接受了结果，连接器会把它当成正常达到长度上限的请求。测试[要求看到撤销状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/engine/test_abort_final_step.py#L280-L319)。这个用例解释了为什么要在更新结果前检查撤销。它使用测试用的连接器，与下面真实 HTTP 运行的观察位置不同。

## 请求槽已经复用，旧批次才确认结果

这次旧请求的提示恰好有 16 项，第一批占一块。引擎已安排输入第 17 个位置，又用了一块。第一次预测得到 6602，客户读到首项后离开。核心处理撤销时，关于旧请求的第 26 和 27 号决定都还没有完成结果确认。

<CloseTrace />

事件 117 最容易误读。调度器已从活动集合中删除旧请求，并把两个块交还给页池。Runner 还保留旧请求到槽 3 的映射。两个观察值可以同时成立。前者是调度器的分配记录，后者要靠下一次发给执行端的决定来更新。显存仍归页池管理。

事件 121 的决定 28 把旧编号列入结束集合，又给新请求安排了三行。到事件 123，槽 3 已登记给新请求。紧接着事件 124 才确认旧决定 27。**如果只凭当前槽号分配结果，旧工作就可能被算到新请求头上。**

实际更新按[该决定涉及的请求编号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2720-L2737)查找仍然有效的请求。旧号已被移除，因此 26 和 27 都没有交付新项。128、132、136 三次确认依次给新号交付 882、11、304。检查归属要同时看决定号、内部请求号和输出内容。这里的决定号由观察程序附加，便于追溯同一份 `SchedulerOutput`。

这组记录能说明主机在哪一步放弃旧结果，不能据此推出 GPU 在事件 117 已停止访问所有旧地址。要证明设备可以安全覆盖一块存储，还得查提交顺序、流依赖和缓冲区寿命。请求号解决了结果归属，无法替设备完成同步。

## 怎样检查一条没有文字的返回

经过这一轮，遇到“没有文字”时，可以先弄清自己在读什么。

- 核心尚未确认工作，或者已确认的工作属于刚被撤销的请求。查看同一份调度决定从安排到确认的记录。
- 核心发来了编号，前端暂时没有交付。检查是否只要最终结果、是否还有别的子请求未完成。
- 前端已经交付，文字却为空。检查本次新增的编号、停止原因和先前已发出的文字。
- 应用写出了响应，客户还没读到。查看两侧的事件和响应是否完整结束。

从一次提交追到这里，相同的外部名字可以对应不同的执行，一次执行也可以跨越许多轮调度。下一步要研究的正是核心怎样决定，每一轮有限的计算位置和缓存块该分给哪些请求。
