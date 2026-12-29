---
description: 从目标位置倒推因果预测行，比较 prompt_logprob_start 的默认策略和显式允许前缀读取时的整页边界。
keywords: prompt_logprobs、prompt_logprob_start、skip_reading_prefix_cache、提示计分、因果语言模型
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import ScoreRows from './ScoreRows.vue'
</script>

# 提示词对数概率需要哪一行隐藏状态

两条请求使用同一段提示。第一条只要求模型继续写，第二条还要知道，模型读到前半段以后，认为用户写下的后半段有多大可能。前缀缓存对这两条请求的价值并不一样。

## 计算已知词元的条件概率

设输入依次为 $x_0,\ldots,x_{n-1}$，模型在位置 $i$ 的最后一层隐藏向量经过词表投影，得到分数向量 $z_i$。因果掩码使这一行只使用到 $x_i$ 为止的内容。它描述的是**下一项**的分布。

给定提示里一个已知的目标 $x_j$，取正确词元所在列的分数，再减去这一整行的对数归一化项。记目标的对数概率为 $\ell_j=\log p(x_j\mid x_{<j})$，则

$$
\begin{aligned}
Z_i &= \sum_v e^{z_{i,v}},\\
\ell_j &= z_{j-1,x_j}-\log Z_{j-1}.
\end{aligned}
$$

同一次前向已经知道 $x_j$，为何不直接用第 $j$ 行打分？那一行已读过答案，预测的是 $x_{j+1}$。用它衡量 $x_j$，条件就错了。没有额外起始输入时，这段提示中位置 0 缺少前一行，对应的[分数槽初始化为 `None`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/logprobs.py#L549-L554)。

若要给一段后缀整体打分，可以按条件概率的链式法则，把后缀各目标的对数概率相加。只要第一个目标要求从 $j$ 开始，就不能丢掉预测它的第 $j-1$ 行。

## prompt_logprob_start 指定预测行，首个目标在下一位置

用 [129 项的提示](../../../../../examples/vllm/results/schedule/scores.txt)。编号从 800 连续到 928，位置仍从零算。先让 `Seed` 处理一次，留下八个整页。现在希望给**位置 64 到 128** 的已知词元计分，并再生成一项。

第一个目标是位置 64 的编号 864。要在位置 63 的输出里取编号 864 的分数，因此[参数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/sampling_params.py#L355-L375)这样写。

```python
params = SamplingParams(
    temperature=0, max_tokens=1,
    prompt_logprobs=1,
    prompt_logprob_start=63,
    skip_reading_prefix_cache=False,
)
```

`prompt_logprobs=1` 控制每个位置要展示的高分候选数，实际提示词元的分数也会保留。即使它不在第一名，也能按真实词元编号找到它。`prompt_logprob_start=63` 指第一行预测，返回结果中第一个有分数的目标位置是 64。

<ScoreRows />

从因果关系看，位置 0 到 62 的隐藏行可以跳过。位置 63 自己仍要进入模型，它需要读取那些跳过位置的 K/V。按每页 16 项向下取整，只能复用 48 项。位置 48 到 62 共 15 行必须重复执行，尽管我们没有要求这些行的分数。

## 允许读缓存和要求提示分数是两个参数

如果删掉示例中的 `skip_reading_prefix_cache=False`，能否仍读到 48 项？[`SamplingParams` 初始化](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/sampling_params.py#L669-L676)在调用者没指定读取策略、又要求提示分数时，会选择跳过读取。随后 [`Request`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L372-L385) 把读取上限设为 0。当显式允许读且指定计分起点时，读取上限才是这个起点。跳过读取也没有关闭整台引擎的缓存写入。

| 续写条件 | 首个计分目标 | 本地实际命中 | 主干输入行数 |
|---|---:|---:|---:|
| 只续写 | 无 | 128 | 1 |
| 从行 63 计分，保留默认读取策略 | 64 | 0 | 129 |
| 从行 63 计分，显式允许读 | 64 | 48 | 81 |
| 从行 64 计分，显式允许读 | 65 | 64 | 65 |

最后两种配置的预测起点只差一行。后一种少算了整整一页，也少返回了一个目标的分数。若用户确实需要位置 64 的分数，不能通过改成 64 来节省计算。要比较提供相同结果的两条路径，应当对照表中第二、三行。

## 从提示计分与续写需求推算最少投影行数

对于 65 个提示目标，从行 63 到 127 需要词表分数。位置 128 还要预测第一个生成词元。如果能够精确选择投影范围，这两项需求合计 66 行。主干多算的 15 个位置，理论上可以在投影前跳过。下一篇直接量出当前运行器送入词表矩阵的形状。
