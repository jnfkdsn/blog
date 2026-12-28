---
description: 根据同一轮采集的关联编号识别图内外工作，解释主干 64 行、注意力 33 行和投影 2 行同时出现的原因。
keywords: 设备轨迹、CUDA Graph、关联编号、FlashAttention、采样
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import LaunchMap from './LaunchMap.vue'
import ExecutionTrace from './ExecutionTrace.vue'
</script>

# 从图启动追到注意力写页、词表投影与选词

现在读第一轮的[设备活动](../../../../../examples/inference-optimization/results/deploy/engine/trace.json)。若在主机端数到 29 次图启动，就把设备上前 29 个内核依次配给它们，第一次配对之后就会出错。第一条图启动记录自己就对应四个内核。

## 按发起调用的关系连接两条时间线

[采集程序](../../../../../examples/inference-optimization/deploy/trace_engine.py)在输入准备、主干、注意力、词表投影和采样的 Python 调用外加了范围标记。注意力嵌在主干内部。先找到发起设备调用的 CPU 线程，在该线程上取包含启动时刻的最内层标记，再通过 `correlation` 关联编号找它提交的设备活动。[提取程序](../../../../../examples/inference-optimization/deploy/extract.py)保留了各组计数与部分原始事件。

| 本次关联编号 | 主机调用 | 设备上实际看见的工作 |
|---:|---|---|
| 125 | `cudaGraphLaunch` | 嵌入和归一化相关的 Triton 内核、一次 BF16 GEMM、两个 Triton 内核 |
| 131 | `cudaLaunchKernel` | `reshape_and_cache_flash_kernel` |
| 167 | `cudaLaunchKernel` | `flash_fwd_splitkv_kernel` |
| 1626 | `cuLaunchKernel` | 投影范围内的一个 CUTLASS 内核 |

这些编号只在同一份采集中有意义。第一行的四个内核共用编号 125。它们各自负责什么，还要对照[第一个编译段](./backbone.md)的输入与输出。不能仅凭一个 `triton_poi_fused` 名字恢复所有融合进去的运算。

<LaunchMap />

比如最后一行，主机约在 5.62 ms 发起调用，设备约在 18.31 ms 开始这个内核，两者使用同一跟踪原点。如果将设备时间戳硬套入当前 CPU 正在执行的函数区间，很可能根本找不到投影函数。中间的时间里设备还在执行排在它前面的工作。

## 64 行查询怎样只更新 33 个位置

第一层的查询、键和值都从补齐后的主干产生。键和值的首维也是 64。如果写页函数按首维直接写入，将多写 31 个没有请求归属的位置。

[FlashAttention 后端](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py#L610-L675)传入键、值和 `slot_mapping`。这条实现的缓存写入按槽表的长度取得有效数。本次槽表只有 33 项，写页内核的网格是 `[33,1,1]`。随后可变长注意力使用 `query[:num_actual_tokens]`，相应地也只写有效输出。变长查询的分界是 0、16、33。读取历史还要结合各自的长度和页表。

这三个数字分别约束不同对象。**主干规格**决定被重放的一组矩阵与逐元素计算。**写槽表**决定本轮追加到哪里。**查询分界和历史长度**决定每个查询可见的键值范围。即使写页网格恰好等于有效行数，也不能从另一个注意力内核的网格直接读出请求长度。

第二轮写页网格变为 `[4,1,1]`。A 只有一个查询，但处理它时已有 16 个旧位置，加上新位置可读 17 项。C 有三个查询，分别能看到一、二、三个位置。两轮的注意力调用次数完全相同，处理的查询与历史却已经变了。

## 词表投影为什么只剩一个两行矩阵乘

最后一个可重放段完成末层注意力之后的计算和末端归一化，交回 `[64,2048]`。此时才轮到[执行器按行选择](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2825-L2852)。

```python
sample_hidden_states = hidden_states[logits_indices]
logits = self.model.compute_logits(sample_hidden_states)
```

第一轮选取第 15、32 行，第二轮取第 0、3 行。[Qwen3 的 compute_logits](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/models/qwen3.py#L280-L329)把选出的两行交给词表处理器。本次模型共享输入嵌入权重，单卡计算完整的 `[2,151936]` 分数表。若把第一轮 64 行全部投影，光输出元素数就是实际的 32 倍。若按 BF16 保存这一步的矩阵乘结果，输出存储会从 593.5 KiB 增到约 18.55 MiB。

跟踪在词表范围内每轮都找到一次设备矩阵乘。定位这次乘法的依据是调用者和实测的输入输出形状。`[8,1187,1]` 的网格本身并不能告诉我们词表究竟选了几行。

## 采样结果何时重新成为输入

本次所有请求都选贪心，没有额外词表限制。[采样器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/sample/sampler.py#L139-L169)取最大分数的下标。采集程序在采样器处理之前保存分数，独立取最大值，再按请求顺序同返回的最新一项核对。

第一轮得到 A 的 6602 和 B 的 26081。第二轮真正读入的四个编号是 `[6602,12522,5193,264]`。A 现在返回累计序列 `[6602,11]`，C 返回 `[882]`。B 的 26081 和最后生成的 11、882 都没有再作为新增位置进入这两轮模型。编号 11 在提示中也出现过，区分这两次出现要用请求和位置，不能在输入表里搜索一个相同的整数就结束。

[第 1 章的 B](../entry/sample.md)曾返回 12095。那时排名第一的也是 26081，但做的是 Top-3 抽样，随机数落进第二名 12095 的区间。这里贪心取第一名。两次的 A 在首轮末拥有相同的词元前缀，首轮重新计算的范围、混批方式和执行器都不同。直接比这两个返回编号，无法测出编译造成的数值差。

## 一次前向怎样把状态交给下一轮

沿 A 走完两轮。第一轮结束时，一份结果留在 28 层的 KV 页里，另一份结果 6602 已经交给调用者。把图切到第二轮，留意这两份结果分别从哪里进入模型。

<ExecutionTrace />

再选 B 或 C。它们和同轮的 A 共用一次主干、同一批设备启动，却各有自己的可见历史和结束条件。给每条请求各记 318 个内核再相加，会把同一次工作重复计算。反过来，把整批输出看成一个结果，也无法判断哪些页还要留给下一轮。

图里一次启动可以对应多项设备工作。若改用逐个提交，哪些工作会消失？[下一节](./attribution.md)固定输入、程序和主干规格，只替换提交方式。
