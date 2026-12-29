---
description: 对照同一条真实预测的两种 logprobs_mode，从五个候选复算截断后的概率，并辨认提示评分的来源。
keywords: logprobs_mode、raw_logprobs、processed_logprobs、temperature、top_k、top_p
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Distribution from './Distribution.vue'
</script>

# 温度、Top-k 和 Top-p 怎样改变返回的对数概率

一条 17 项的提示，模型选中了 26081。一次返回它的对数概率为 $-0.81305$，另一次是 $-0.69315$。两次首行词表中分数最高的两项完全相同，种子也相同。变化来自接口决定向调用者报告哪一个分布。

这里换回[第 12 章的 B](./vocab.md)，后面几节都用这份 17 项提示。它与第 5 章用于测试分块的 55 项提示不同。同行请求叫 Long，长度 55。B 设温度 0.8、`top_k=5`、`top_p=0.9`，生成时请求 `logprobs=3`。温度控制分数的缩放，Top-k 和 Top-p 依次缩小可选范围。`logprobs` 决定给调用者展示多少个高分候选，另外还要保证选中项的分数可取。

## 在 Top-k 的五项中用累计概率保留两项

设原始分数为 $z$。对任意温度 $T>0$，不考虑偏置和惩罚时，两个候选的概率比为 $\exp((z_a-z_b)/T)$。降低温度放大分数差的作用，但不会打破相等关系。这里前两项都是 29，第三项是 27。除以 0.8 后，第三项相对于第一项的权重只剩 $e^{-2.5}$。

<Distribution />

按前五项保留分数，在五项内重新归一化。前两项合计约占 93.6%。累积阈值 0.9 在第二项跨过，因此这组输入最终只剩两个有限分数 36.25。再次归一化，二者各占一半。真实记录中的 `finite=2` 和候选分数可以逐项核对。图里只使用已经通过 Top-k 的五项，不能凭这五项恢复原词表的归一化常数。

## 两种 logprobs_mode 对应的概率分布

[采样器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L145-L189)保留原始分数的引用。需要处理时，[另一份连续 FP32 张量](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L242-L286)承接修改。采样得到指定编号后，再根据 `logprobs_mode` 选一份分数计算返回值。

| 请求相同，输出模式不同 | 26081 的对数概率 | 含义 |
|---|---:|---|
| [raw_logprobs](../../../../../examples/vllm/results/runner/raw.txt) | −0.813047 | 该编号在处理前整张词表上的概率约 0.4435 |
| [processed_logprobs](../../../../../examples/vllm/results/runner/processed.txt) | −0.693147 | 该编号在本次截断后分布中的概率为 0.5 |

第二次生成时，B 选中 1637，处理后支持集只剩它自己。于是处理后对数概率为 0，原始值约为 $-0.000302$。在评估模型给一段文字的似然时，若把这种 0 解释成“模型本来就确信概率为一”，会把采样约束混入模型评价。

完整链路里还可能有其他约束。[处理器顺序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L66-L82)先放入偏置、惩罚、禁词等，随后还有强制约束、温度、最小概率以及 [Top-k、Top-p 过滤](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L298-L364)。例如分数为 4，先加 2 再对正分数除以重复惩罚 2，结果是 3。交换顺序就得到 4。若模型运行器在进入采样器前已经[应用语法掩码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1821-L1840)，采样器眼中的原始输入也已经受限。本次没有这种掩码。

## 提示词分数为什么要另找一批行

要给 B 的最后一个提示词元计分，用的是它**前一行**的分布。要为 B 生成第一个新词元，用的是提示的最后一行。模型运行器在 [sample_tokens](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2394-L2444) 中分别调用采样和提示评分，后者拿的是主干隐藏状态和词表投影函数，可以访问选行之前的输入位置。

[第 8 章](../schedule/projection.md)的提示评分要跨分块收集，目标编号在输入中已经确定。本章生成评分先决定目标编号，再返回相应分数。两者都能得到对数概率，检查时必须同时写清位置、目标编号和所用分布。
