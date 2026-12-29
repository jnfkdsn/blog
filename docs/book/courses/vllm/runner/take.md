---
description: 分开推导输入偏移、预测偏移和展开的请求槽，在普通生成与草稿验证中追踪每一行的归属。
keywords: logits_indices、cu_num_logits、expanded_idx_mapping、draft token、bonus token
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Take from './Take.vue'
</script>

# logits_indices 怎样从模型输入行选出预测行

一次前向得到 $N$ 行隐藏状态。若把每行都乘上词表矩阵，Qwen3-1.7B 的每一行就会从 2048 个分量扩展到 151936 个分数。一批中间位置只需要为后继提供上下文。普通生成时，词表投影可以晚到挑完行以后。

## 输入偏移和预测偏移为何需要两套

[19 行的混批](./rows.md)中，A、B、C 的最后一个输入分别在第 0、9、18 行。普通路径每条取一次，`logits_indices=[0,9,18]`。投影后，B 的 151936 个分数在第 1 行。三条请求原来占多长，到这里已经无法从投影矩阵的形状恢复。

若 B 这次还带了候选续写，情况就不同。给定此前已确定的最后一项 $x$，草稿模型建议紧跟着写 $d_1,d_2$。目标模型一次读入 $[x,d_1,d_2]$。在 $x$ 这一行给 $d_1$ 评分，在 $d_1$ 这一行给 $d_2$ 评分。如果两项都接受，$d_2$ 这一行还能预测额外一项。因此常规的一条线性草稿有 $k$ 项时，要准备 $k+1$ 行预测。最终接受多少，此时还不知道。

<Take />

对请求 $i$，记输入起点表为 $s$，需要预测的行数为 $m_i$。[这条执行路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1567-L1596)另做一次前缀和，形成 `cu_num_logits`，记为 $c$。第 $i$ 个请求在投影中占 $[c_i,c_{i+1})$。这些行从它自己的输入段末尾向前取 $m_i$ 行。把 `logits_indices` 记为 $L$。对于 $0\le j<m_i$，

$$
L[c_i+j]=s_{i+1}-m_i+j.
$$

在[生成索引的内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L449-L480)中，可以逐项找到这个减法。它先写索引，再看当前行是否已经越过预填充边界。即使尚未读完整个提示，当前段也可以已有一条预测行。是否交付留给[采样之后](./valid.md)判断。

## 按预测行展开请求槽与局部序号

设 D、T 在批次中的状态槽依次为 3、1。D 有一个草稿，T 只有一个提示尾项。输入按 D、T 排列，预测行分别为两行和一行。`idx_mapping=[3,1]`，按它直接查第三行会越界。设备把它[展开](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L747-L777)为 `[3,3,1]`，请求内序号则是 `[0,1,0]`。这样每行都能查到正确的温度、惩罚参数与历史归属。

想象程序把三行误归为 `[3,1,1]`。仍有三个合法索引，词表矩阵的形状也没变。只在两条请求使用不同规则时，第二行才明显违反 D 的约束。检查这种错误，要从预测行沿着 $c$ 找回请求，再沿 $s$ 找输入位置，两者应该指向同一个请求。

这里讨论单卡执行。普通生成每条请求取一行，验证 $k$ 项线性草稿时取 $k+1$ 行。图中草稿分支是按源码推演。[真实混批](../../../../../examples/vllm/results/runner/chunk.txt)只走普通生成。对提示中每项都要求分数时，另有[提示评分路径](../schedule/projection.md)，不能对着这张选行表去数所有词表投影。
