---
description: 沿 Qwen3 的两次真实调用重建请求顺序、输入行、位置、物理槽与取分行，区分调度和模型执行。
keywords: vLLM V1、模型执行、混批、Qwen3、页表、logits_indices
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import BatchRows from './BatchRows.vue'
</script>

# 两轮 vLLM 执行中的请求表、位置与 KV 页号

前两章从这次运行中抽出四行隐藏状态，单独构建了缩小的投影。现在回到产生这些行的完整模型。vLLM 仍运行原生全词表投影，没有加载前面的 AOT 或 TensorRT 文件。

第一次推理，用户送来两条请求。引擎准备了 33 个输入位置，模型主干返回 64 行，最后只有两行进入词表投影。第二次推理，仍然是两条请求，主干却只返回四行。要解释这组形状，先要知道这两次的“两条请求”分别是谁。

本章沿 [vLLM 0.11.2 的一次本机运行](../../../../../examples/inference-optimization/results/deploy/engine/steps.json)追踪。模型为 Qwen3-1.7B，28 层，BF16，单张 RTX 4060 Laptop GPU。采用 V1 同进程同步调度，关闭前缀共享与投机解码，使用 FlashAttention 后端和分段 CUDA Graph。输入直接采用词元编号，不经过聊天模板。这里不会把 HTTP 到达、分词或返回网络的时间算给引擎。

## 一次 step 从哪里开始

在[本章的入口程序](../../../../../examples/inference-optimization/deploy/trace_engine.py)里，外部调用者先用 `add_request` 登记输入与生成上限，再调用 `LLMEngine.step()`。这次选择的[引擎核心路径](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core.py#L327-L360)先调度，将每条请求本轮分到的词元数等信息交给模型执行器。执行器在本地 worker 上运行模型，需要时另外发起采样。核心拿到编号后推进请求状态，外层再按请求组织返回值。

所以一个 step 不等于“把每条提示完整算一遍”，也不等于“把某个请求一路生成到结束”。本次没有长提示被继续切块，也没有一条请求本轮预测多个位置。每个在场请求本轮恰好需要一个输出。

| 请求 | 输入 | 要求生成 | 第一次参与 |
|---|---|---:|---|
| A | [开篇的星期序列](../entry/rows.md)末尾再加一个逗号，16 项 | 2 项 | 第一轮 |
| B | 询问法国首都，17 项 | 1 项 | 第一轮 |
| C | `Once upon a`，3 项 | 1 项 | 第二轮 |

A 追加的逗号是编号 11，正好填满一页。第一轮后，B 已满足长度要求，A 只生成了一项。此时再登记 C。第二轮既有正在续写的 A，也有刚开始预填充的 C。

## 从每条请求的进度推到每一行的地址

设本轮请求按执行器打包顺序排列。请求 $i$ 先前已经计算了 $p_i$ 项，这轮分到 $q_i$ 项。定义偏移 $a_0=0,\ a_{i+1}=a_i+q_i$。那么第 $j$ 个新增词元在当前输入中的行号是 $a_i+j$，在自己序列里的位置是 $p_i+j$。同一个 $j$ 映射到两套坐标。

对于页长 16，用 $P_i$ 表示请求自己的物理页表，位置 $t$ 的写槽为

$$
s(i,t)=16P_i[\lfloor t/16\rfloor]+(t\bmod16).
$$

第一轮，A 从偏移 0 开始，用页 11。B 从偏移 16 开始，用页 12、13。最后一个输入在打包表中是第 32 行，在 B 中是位置 16，落入槽 $16\times13=208$。这些下标都从零开始。

<BatchRows />

第二轮 A 的第一个新输入是上一轮刚选出的 6602。它排在输入第 0 行，在 A 中已经是位置 16。它还没有写入过 KV，页 11 也已经满了。页表变为 `[11,14]`，这次实际写槽是 224。C 排在输入第 1–3 行，位置从 0 起，写槽 240、241、242。B 的页号没有移交给 C。这次分配反映当时的页池，换一次运行时应根据新页表推导。

## 读出分数的行与写入历史的行

本次每条请求只用本轮末行预测下一个词元。[输入准备代码](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L1349-L1366)从累积偏移中选取 `query_start_loc[1:] - 1`。

| 轮次 | 请求顺序 | 累积偏移 | 各自计算后长度 | 取分行 |
|---|---|---|---|---|
| 一 | A、B | 0、16、33 | 16、17 | 15、32 |
| 二 | A、C | 0、1、4 | 17、3 | 0、3 |

第二轮 A 的长度是 17，取分行为 0。若用长度减一得到 16，这个下标甚至不在本轮输入中。反过来，若拿取分行 0 当作 A 的写入位置，就会覆盖第一项历史。这里恰好是每个末行都产生一个应交付的编号。

分块处理提示时，这个版本的非投机路径仍会选取每条请求本次的末行，只是在提示尚未完成时[丢弃该行的采样结果](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2489-L2494)。若还要为提示本身计分，[另一处调用](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L3495-L3511)会另取隐藏行做投影。投机验证则可能在一次调用中取多行。处理了多少行、投影了多少行、最终交给请求几个编号，要分开核对。

在[采集记录](../../../../../examples/inference-optimization/results/deploy/engine/steps.json)中，`scheduled` 是调度器交付的数量，`order`、`positions` 与 `take` 来自输入准备，`tables`、`slots` 来自实际注意力调用。先用前两类数据和页表重建写槽，再与 `slots` 逐行比较，便能查出一次位置错用。[离线复算程序](../../../../../examples/inference-optimization/deploy/report.py)也做了这项检查。

至此，第一轮的 33 和 2 已经确定。调度器没有给任何请求分配剩下的 31 行。64 这个数要到[主干的执行选择](./backbone.md)里去找。
