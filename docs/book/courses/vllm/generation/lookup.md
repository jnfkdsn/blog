---
description: 在真实 Qwen3 提示上复算最长匹配、最近位置和缺项填充，追到下一轮的三个实际输入。
keywords: vLLM、ngram_gpu、历史查找、草稿生成、Model Runner V2
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import LookupTrace from './LookupTrace.vue'
</script>

# ngram_gpu 如何从提示与生成历史中查找候选词元

自回归解码连续生成三项，通常需要三次目标模型前向。根本原因在于第二次的输入要等第一次选完。但处理一段已知文本时，因果注意力可以一次给出每个位置的预测。如果能够先猜一小段文本，目标模型就有机会把几次预测放到一起。**提前给出输入**和**决定哪些预测有效**是两件分别可以优化的事。

第 29 章先研究这段输入怎样构造，再看真正决定输出的验证器。这里采用 vLLM 0.36.0 的 Model Runner V2、单卡即时执行和 `ngram_gpu`。它直接查找这条请求的历史，既不用多加载一个模型，也没有第二套模型的键值需要维护。

## 一段真实的提示

给 Qwen3-1.7B 的输入是

```text
Berlin is the capital of Germany. Paris is the
```

要求续写符合 ` capital of (Germany|France)\.`，开头有一个空格。第一次前向给出了 ` capital`。此时历史末尾的三个词元刚好在前半句出现过。把前一次出现之后的两个词元取出来，就得到 ` of` 和 ` Germany`。它们都是语法允许的选项。

[原始记录](../../../../../examples/vllm/results/generation/cities.json)保存了分词器的解码结果。图中用点号标出词元开头的空格。留意最后的 ` capital`，它是目标模型第一轮选出来的，尚未作为输入经过目标模型。

<LookupTrace />

这个时刻很重要。若在第一次采样之前查表，看到的是 ` is`、` the`，连首个候选的位置都不同。[模型运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2491-L2535)先把本轮选出的结果写进设备上的历史，才调用 `propose`。后者得到的是更新后的序列。

## 怎样并行选出一段匹配

设当前序列长度为 $N$。对每个允许的匹配长度 $n$，考察起点 $p$。它必须落在 $0$ 到 $N-n-1$ 之间，并且对每个 $j=0,\ldots,n-1$ 都满足

$$
x_{p+j}=x_{N-n+j}.
$$

上界排除了当前后缀自己，还保证旧片段后面至少有一个可读的词元。没有要求两个片段完全分离。对重复串，重叠的匹配也可以提供下一项。

本例取 $n=2,3$。两个长度都匹配，起点分别是 2 和 1。怎样让不同线程块得到一致的答案？[扫描内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L51-L88)把两级优先顺序编码为一个整数。用 $L$ 表示传入内核的序列容量，分数为

$$
n(L+1)+p+1 .
$$

先比长度，长度相同再选靠右的一次出现。起点项的差距小于 $L+1$，所以更短的匹配不会因为更靠右而胜出。分数 0 留给没有匹配的位置。候选起点可以分块并行检查，块内只需取最大值。[第二个内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L105-L148)汇总各块最大值，减一、整除、取余，还原 $n,p$。这一次 $p+n=4$，从位置 4 依次读出编号 315 和 9856。

当找不到匹配，或可复制的后续不足两个时，本实现把空缺处填成最后一次选中的词元。它是一个真实编号，仍要接受验证。例如本段下一轮改选 ` France` 后，历史中没有较早的 ` of France`，草稿变成两次 ` France`。这种填充可能碰巧猜中，与调度器表示“尚不知道内容”的 −1 有本质区别。

## 下一次前向把三行放在一起

[组合输入的内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L452-L493)用当前请求的状态槽，取出上一轮选中的 6722 和刚才的两个草稿。于是第二次前向实际读入

| 位置 | 词元 | 来源 |
|---:|---|---|
| 10 | ` capital` | 上一轮的目标模型 |
| 11 | ` of` | 第一个草稿 |
| 12 | ` Germany` | 第二个草稿 |

这里还没有决定要把 Germany 交给用户。历史查找只关心词元是否重复，不知道句子的主语从 Berlin 变成了 Paris。接下来要从这三行分数里[找出第一个分歧](./verify.md)。
