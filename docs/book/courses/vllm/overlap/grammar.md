---
description: 逐位还原 9X8Y 的四份真实词表掩码，定位语法状态如何限制延迟采样和下一批前向。
keywords: vLLM、结构化输出、词表掩码、deferred_step、异步采样
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import DelayedMask from './DelayedMask.vue'
</script>

# 结构化生成为什么可以提前前向，却要推迟采样

把输出限制为四位数字，模型连续给了四个 9。[实际记录](../../../../../examples/vllm/results/overlap/grammar.txt)中，第二位的前向在第一位确认前已经提交，采样却等到确认之后才发生。四个位置上都看到了编号 24，单凭这个结果，很难判断等待有没有必要。

改用一个更容易暴露错误的约束。正则表达式就写 `9X8Y`，只允许这一串字符。这个实验只想观察掩码，因此有意不给模型选择余地。在本模型的词表中，四个位置各只允许一个编号。

| 输出位置 | 已被语法接受的前缀 | 本次允许的编号 | 对应字符 |
|---|---|---|---|
| 1 | 空 | 24 | 9 |
| 2 | 9 | 55 | X |
| 3 | 9X | 23 | 8 |
| 4 | 9X8 | 56 | Y |

这些集合取自[第二次运行](../../../../../examples/vllm/results/overlap/alternate.txt)中的 `mask` 事件。[采集器](../../../../../examples/vllm/overlap/capture.py)读取调度器生成的整数位图，按每个字的低位到高位展开，记录允许的词表下标。表里只有一项，是掩码本身给出的限制。只检查最终字符串，无法断定采样时曾经允许哪些别的字符。

## 一次采样要等两份不同的数据

第二次前向依赖上次在设备上选出的 24。它在计算“提示后面已有 9”时的隐藏表示，依靠[上次采样槽](./device.md)就能取得输入。此时要选出 X，还需要知道 9 已经让语法走到哪个状态。

可以将语法看成一个状态机。处在状态 $s$ 时，用集合 $A(s)$ 表示下一项允许使用的词表编号。接受编号 $x$ 后，状态变为 $\delta(s,x)$。下一步应当在 $A(\delta(s,x))$ 中选择。真实词元可能覆盖多个字符，允许集合按完整词元与语法的相容性计算。这个例子的好处是，状态恰好可以用眼前的字符前缀表示。

<DelayedMask />

如果在第二行继续使用只允许 24 的掩码，哪怕隐藏表示完全正确，词表里正确答案 55 也已经被排除了。这种情况下，必须先更新语法，才能把正确的约束交给[执行端采样器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1821-L1843)。

## 核心在哪里暂停，在哪里接续

在 [AsyncScheduler](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/async_scheduler.py#L30-L50) 里，带语法的请求如果还有**先前**的输出占位，调度器就把 `pending_structured_output_tokens` 置真。判断要发生在本次占位增加之前。否则第一批也会等一个并不存在的前驱。

这次真正生成字符的决定从 ⑥ 开始。对照文件中的事件号，读第 ⑦ 份决定。

| 事件 | 核心与执行端的动作 |
|---|---|
| 27、28 | 安排并提交 ⑦ 的前向，暂存决定和前向 Future |
| 29、30 | 取回并确认 ⑥，调度器[让语法接受 24](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2843-L2855) |
| 31 | 为 ⑦ [生成掩码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2603-L2626)，当前前缀已有 24，只允许 55 |
| 32 | 调用 ⑦ 的采样，取得异步输出凭据 |
| 33 | 前端交付 ⑥ 的 24，队列里留下 ⑦ |

这种安排把真正依赖语法的部分推迟到旧结果回来之后，保留了新前向提前提交的机会。`deferred_step` 里保存决定和前向 Future。Runner 里的 [ExecuteModelState](./owners.md) 此时仍要保存 ⑦ 的隐藏状态，两者各有用途。

队列更深时，取回最早的一批未必足够。[核心](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L853-L891)还要检查队列里是否有决定与待采样批次[共享请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/output.py#L387-L390)。例如旧队列依次为只含 A、只含 G 的两批，待采样的是 G。确认 A 后，影响 G 的那批仍未确认，必须再等。若旧队列只剩无关的 A，就不需要等它清空。这个判据比较的是整份决定的请求集合，可能让同批其他行也一同等待。

只要仍有延迟采样挂着，循环就不会再发新的前向。这样才不会覆盖仍要交给采样的那份临时状态。至于最初几次零行，日志里的请求还在 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，那是[准备语法](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L163-L185)的等待。复跑时准备花多久会改变决定编号，找 `grammar_wait` 和同一请求前后的 `mask` 更可靠。
