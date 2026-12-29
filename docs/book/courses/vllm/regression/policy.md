---
description: 实现一个可撤回的图分派策略，用相邻行数和受保护的分支限定行为，区分单批不用图与关闭编译。
keywords: vLLM、Worker、CUDA Graph、填充开销、图分派
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import PolicyBoundary from './PolicyBoundary.vue'
</script>

# 在 vLLM Worker 中修改分段图的重放条件

[前面的修复](./history.md)尽量让已有的图被找到。这里研究另一项独立改动。一批提示共有 33 行，最近的分段图要处理 64 行。如果只执行 33 行，少做的计算能否抵消逐个提交内核的代价？

要判断这个想法是否值得采用，先把它改写成一条可以随时撤回的执行策略。以下用课程固定版和普通 Qwen3-1.7B，不开投机解码。上一节的历史版本只用于还原回归。

## 估计填充代价时，哪些工作会随行数增长

分段图中的线性层按对齐后的形状读入隐藏向量。真实行数从 32 增到 33 时，选择的规格从 32 跳到 64。若某次投影是宽度为 \(K\) 的输入乘 \(K\times N\) 权重，额外 31 行的稠密乘加约为 \(2\times31KN\) 次浮点运算。

这并不意味着墙钟时间翻倍。矩阵很窄时，两个规格可能取用同样多的权重，甚至排成同样多的线程块。注意力还要看真实序列长度。A、B 两条请求只取两行算词表，填充也没有给它们新增 31 份输出。另一方面，放弃重放以后，主机可能需要提交数百个内核。

把这些差异暂时压成一个可检验的猜测。设真实行数为 \(n\)，原分段图规格为 \(p\)。在至少 33 行时，若多出来的行数超过真实行数的一半，就试一次无图调用。等价的整数判断是 \(2p>3n\)。选一半是为了让同一规格内同时出现改变与保留两类输入，尚无性能上的最优性依据。

<PolicyBoundary />

## 在图管理器返回之后改哪一个对象

[Runner](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1959-L2008) 已经知道有几条请求、多少真实行，以及它们能否按解码处理。[单卡分派](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/dp_utils.py#L293-L317) 调用图管理器，返回的 `BatchExecutionDescriptor` 随后决定怎样准备输入。这里正好可以在**确定原规格之后、安排填充之前**改变决定。

[读者工程的 Worker](../../../../../examples/vllm/regression/pad_policy.py) 用 `EngineArgs(worker_cls="pad_policy.GuardedWorker")` 载入。它先让父类完成编译、预热与捕获，保存当前管理器的 `dispatch`，随后只替换这个实例的方法。决策函数的核心可以写成以下两行，`eligible` 包括下文的所有限制。

```python
if eligible and 2 * desc.num_tokens > 3 * rows:
    return Desc(cg_mode=Mode.NONE, num_tokens=rows, num_reqs=requests)
```

分段图的描述符把 `num_reqs` 留空，表示不按请求数补齐。返回无图描述符时要同时恢复真实行数和请求数。只把模式改成 `NONE` 而沿用 64 行，测试到的会是「放弃重放但保留填充」。只改行数却仍请求重放，则可能去找一张没有捕获过的图。

沿[前向调用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2236-L2290)再走一步。整图直接重放。分段路径经 `run_pw_graph`，新路径直接调用模型。此时上下文里的重放模式变了，[图包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L237-L255)会把调用交给被包装的程序。编译配置和已装入的程序仍在。若启动时设置 `enforce_eager=True`，连整个编译条件也换掉了，无法单独检验这一改动。

## 给局部修改画出边界

本实验使用普通 Qwen3，限单卡、无适配器和单微批。只处理 1–4 条请求、33–192 行、原选择为分段图、未提供等长条件和解码长度上界的批次。这可以包括混合批，不能把它简化成「所有请求都在预填充」。碰到整图、原本无图、有效的解码条件或不同的拆批方式，就原样返回。多卡还要保证各卡就填充和执行模式达成一致，不能逐卡照搬。

在本实验的规格中，64 行对应 33–42，128 行对应 65–85。192 行要求 \(n<128\) 才能触发，而选到它时至少已有 129 行。因而所有改变恰好落在前两个区间。[边界测试](../../../../../examples/vllm/regression/boundaries.py)遍历真实行数和请求数，另造一个 42 对 63 的相等条件，专门区分 `>` 和 `>=`。这项测试即使没有模型也能失败。

如果替换生效，A、B 合批的 33 行应该走无图调用。等下一轮只剩 A 的一行解码，应该继续重放整图。下面[同时打开异步调度和编译](./matrix.md)，检查这两项预测在真实引擎里是否都成立。
