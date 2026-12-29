---
description: 追踪两块真实输入经过词表投影、跨块合并和前端补位的过程，用同一次前向的 logits 验证目标分数。
keywords: PromptLogprobsWorker、logits、log_softmax、分块计分、数值误差、logprobs
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Projection from './Projection.vue'
</script>

# 分块计分时，投影的行数与返回的分数为何不同

在 [`VFrom63` 的记录](../../../../../examples/vllm/results/schedule/scores.txt)中，主干执行 81 行，提示计分路径也投影了 81 行。前端返回 65 个目标的分数。此外，采样路径还有两行单独的词表计算。要把这些数对上，得先分清投影发生在切片之前还是之后。

## 采样和提示计分如何分别做词表投影

单卡的普通生成路径先按 [`logits_indices`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1818-L1821) 取出每段输入末行做采样投影。[尚未读完整段提示](./decision.md#调度顺序与设备取行顺序可以不同)时，有效生成数为零，这个中间结果不会接到序列后面。

另一个使用者是[提示计分器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2415-L2425)。它接收本批的隐藏状态、请求位置与已知编号。对本例的 `prompt_logprobs`，[是否需要分数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/prompt_logprob.py#L136-L153)决定要不要进入计算。进入后，[这条路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/prompt_logprob.py#L162-L178)先对有效输入行计算分数，随后在请求内选出需要的区间。它还有一层[限制临时张量大小的内部切分](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/prompt_logprob.py#L290-L317)。本实验每批不超过 64 行，一批内只需一次提示投影。

<Projection />

两个不同的“分块”值得分清。调度器把一条请求分配到两次模型调用，改变了每轮真正执行的输入。计分器内部的切分发生在已有隐藏状态上，目的是避免一次物化过大的行数乘词表大小的矩阵。

## 第一块的末行为什么要保留

计分从行 63 开始。在这份记录里，第一批执行位置 48–111，第二批执行 112–128。两批合起来，提示投影处理 $64+17=81$ 行，采样另取两行。按算过的行次计共 83，按不同的输入位置计只有 81。

第一批里，位置 63 是批内下标 15。去掉前 15 行，保留 63 到 111，共 49 行。位置 111 预测的目标 112 虽然要到下一批才作为模型输入，它的编号 912 已经在请求里。GPU 上[取出目标编号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/prompt_logprob.py#L249-L265)时，从已知序列按行位置加一去读。无须等目标位置本身执行完。

第二批从 112 开始，保留 112 到 127，共 16 行。到 128 时，下一项已经超出提示范围，因此只在**完成提示的这一批**从计分区间末尾去掉一行。[切片与合并](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/prompt_logprob.py#L180-L233)先暂存第一批结果，最后把 $49+16=65$ 行一起交出去。若每一批都各减去末行，就会漏掉目标 112。

前端在位置 0 之外，还为[起点之前的 63 个预测行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/logprobs.py#L44-L60)补入空值。于是位置 0 到 63 为空，位置 64 到 128 有分数。只统计目标数量还不够，整段平移一位同样可能得到 65 个数。

## 先用同一次前向检查行号和列号

[采集程序](../../../../../examples/vllm/schedule/observe.py)在提示投影返回时旁路读取 logits，转成 FP32 做 `log_softmax`，再按原始提示取真正目标所在的列。实际交付的分数仍由 vLLM 自己计算。两条路径分别写入 `prompt_logits.check` 和 `deliver.items[].scores`，每项都是目标位置、目标编号、对数概率。

例如位置 112 的隐藏行预测目标 113，编号为 913。同一次执行中，独立计算约为 $-10.029913$，交付约为 $-10.029914$。用 `python3 schedule/read.py 8` 可以检查所有目标。在这组记录里，两种读法的最大绝对差约为 $9.54\times10^{-7}$。

这项检查能发现切片错位、目标列错误或分块合并遗漏。两条路径共用了同一份 logits。如果更早的模型输入就错了，二者仍可能一致。读者程序还要从 `add` 重建输入区间，核对设备回读的位置、编号、页表与写入槽。

## 不同前向的分数从哪一行开始分歧

保留默认跳读策略的 `VDefault` 和显式读取的 `VFrom63` 都要求相同的 65 个目标。实际对照时，目标 64–112 完全一致，113–128 共 16 项出现差异。最大绝对差约 0.05451，出现在 113。它在默认路径得到约 $-10.084424$。

回到产生这个分数的行 112。默认路径在一批 64 行中处理位置 64–127，而显式读取路径在一批 17 行中处理 112–128。第一次不一致恰好落在后者切换批次的地方。这是进一步定位的起点。两次执行的历史来源、前向形状和投影形状都发生过变化，单凭最终分数不能判明是哪个算子引入了差异。

若要继续查，可以先保存位置 112 的同一份末层隐藏向量，让它分别参与两种形状的词表投影。若差异在投影以前就已存在，还需沿层比较。把同次执行的交付检查和跨次执行的数值对照分开，才不会拿后一项的差值去掩盖前一项的索引错误。

[第 15 章的对照实验](../runner/isolate.md)实际做了这两步。保持 17 行的投影形状，只换入默认路径的那一行隐藏状态，目标分数已经恢复。再沿模型向前追，首层的门控乘积仍相同，降维投影的输出开始不同。
