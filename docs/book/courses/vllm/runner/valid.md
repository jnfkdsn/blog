---
description: 从反复出现的编号 198 追到 num_sampled 和 post_update，分清投影行、候选、计算进度与有效输出。
keywords: num_sampled、num_rejected、post_update、chunked prefill、sampled_token_ids
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Candidates from './Candidates.vue'
</script>

# 分块预填充为何有采样候选却没有输出

同一条请求 B，模型连续三次都选中 198。调用者前两次没收到它，第三次收到一次。要是只在输出队列附近找原因，很可能把这段现象解释成延迟发送。其实，前两次的 198 从来就不应该作为输出。

这里回到[第 5 章用 55 项连续编号构造的 B](../../../../../examples/vllm/results/runner/chunk.txt)。它的第 15 个输入是 514，后面是用户已经给出的 515。第一轮只算到 514，实测这一行的贪心候选为 198。但引擎的任务是接着**整条提示**继续生成，不能因为前缀暂时处理到这里，就用预测改写后面的已知内容。

## 预测行数与有效采样数

普通单卡生成时，[模型运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1817-L1853)对每条请求取段末隐藏行，统一交给模型做词表投影，再进入采样器。这份实现把预测行的选取和有效项数的判定分开。前者面对的是整齐的分数矩阵，后者关心每条序列还剩多少已知编号没算。

<Candidates />

[采样器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L184-L226)在这条无草稿路径调用[有效计数内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L541-L566)。设当前驻留时收到的预填充长度是 $f$，本轮开始前已算到 $p$，本次输入 $q>0$ 行。这一轮的候选数为一，有效数为

$$
m=\begin{cases}
0,&p+q<f,\\
1,&p+q\ge f.
\end{cases}
$$

恰好等于 $f$ 的那一轮，提示末行已经能预测未知的下一项。恢复请求则可能包含先前已生成的词元，要与本次的 `prefill_len` 比较。这里的 0 是尚在处理已知输入，`num_rejected` 仍为 0。没有发生投机拒绝。

## 已计算长度与已知总长度的两条更新规则

设备[更新持久状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L611-L659)时，两种长度分别变化。普通路径的已计算长度增加 $q$，已知总长度只增加 $m$。$m=0$ 时，已有的键值仍然有效，采样候选却不会写进新增词元，也不会更新上次有效采样。

第二轮结束时，B 还剩位置 46 至 54。第三轮全批的第 0 行是 A 的 16，B 这一段从第 1 行开始，首项是 546。第三轮末尾取得的 198 才进入已知序列，第四轮在位置 55 读到它。把首轮的 198 换成另一个候选也不应改变后续输入。把第三轮的 198 换掉，则第四轮开始就是另一条生成轨迹。

因此，看 `sampled_token_ids` 时必须同时读 `num_sampled`。若希望省去不必要的投影，一种可能的改法是提前筛掉未完成提示的那些行。第一轮确实能把两行投影降为一行，但还要重建索引，让结果回到原请求，处理整批都没有有效预测的情形，并考虑变动的输出形状。当前实测说明节省的机会在哪里，尚未比较两种实现的耗时。
