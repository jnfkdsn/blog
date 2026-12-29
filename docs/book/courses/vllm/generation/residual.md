---
description: 从联合概率表推导逐词拒绝采样，在 vLLM 的 GPU 内核上分开验证概率草稿、确定草稿和被禁用的词元。
keywords: vLLM、拒绝采样、DraftLogitsCache、残差分布、Gumbel
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import MassTable from './MassTable.vue'
</script>

# 随机验证如何用草稿概率和残差恢复目标分布

想让模型按概率续写时，即使草稿不是目标模型最喜欢的词元，也可以接受。判断的依据是**它被提议得是否过于频繁**。

固定同一段已接受的历史。记下一项的目标分布为 $p$，提议分布为 $q$。设三个词元 A、B、C 的概率如下。

| 词元 | 草稿 $q$ | 目标 $p$ | 最多可以直接保留 |
|---|---:|---:|---:|
| A | 4/8 | 2/8 | 2/8 |
| B | 2/8 | 3/8 | 2/8 |
| C | 2/8 | 3/8 | 2/8 |

若提议八次，平均有四次 A，目标只需要两次。把 A 的一半机会让出来，其中一半补给 B，另一半补给 C。B、C 原本就出现得少，提议到了都可以留下。

## 被拒绝之后，为什么不能从目标分布重抽

对已经提议的 $x$，有 $q(x)>0$。按 [Leviathan 等人的逐词验证](https://arxiv.org/abs/2211.17192)，接受概率取

$$
\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right).
$$

要直接输出 $x$，先得提议它，再接受它。这两件事一起发生的概率记为 $m(x)$，它等于 $q(x)\alpha(x)$，也就是 $p(x)$ 和 $q(x)$ 中较小的那个值。

拒绝的总概率为 $Z=1-\sum_x m(x)$，本例为 $1/4$。各列还缺少的概率是 $p(x)-m(x)$，总和恰好为 $Z$。当 $Z>0$ 时，我们就按这些缺口的相对大小重新抽样。用 $[u]_+$ 表示取 $u$ 和零之间的较大值，重采样的分布为

$$
r(x)=\frac{[p(x)-q(x)]_+}{Z}.
$$

最终输出 $x$ 有两条互斥路径。直接接受贡献 $m(x)$，拒绝后补回 $Zr(x)$。后一项正好填上了前者与目标之间的缺口。

$$
\begin{aligned}
Zr(x) &=p(x)-m(x),\\
m(x)+Zr(x)&=p(x).
\end{aligned}
$$

$p=q$ 时拒绝事件概率为零，无需定义一次除以零的重采。若某项从不被草稿提出，却有正的目标概率，它仍然可以从残差中出现。

拒绝率还可以直接从两行概率的距离读出来。因为 $p$ 和 $q$ 的总和都是 1，所有缺口之和必然等于所有多余部分之和。两者相加就是各列概率差的绝对值之和。所以

$$
Z = \frac12\sum_x|p(x)-q(x)|.
$$

这是**同一前缀上草稿与目标**的总变差距离。[国家名实验](./verify.md)的 0.55261 比较了**两个不同前缀上的目标分布**，不能把它当成拒绝率。

<MassTable />

假如拒绝后直接按 $p$ 重抽，A 已经有 $1/4$ 的直接接受概率，又得到 $(1/4)(1/4)$，总计 $5/16$。这种实现会正常结束，每个输出都合法，长期频率却错了。

## 引擎从哪里取到这两列概率

目标一侧，[模型运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1812-L1857)把语法限制施加到词表分数上。[验证器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L268-L306)还会应用请求的采样参数。公式里的 $p$ 要对应这条实际路径的目标分布。若词元已被禁止，$p(x)=0$，它被提议多少次都不应通过。这个局部目标也不同于[以整句合法为条件的分布](../../inference-systems/decoding/condition.md)。

提议一侧，先看[生成草稿的方式](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/speculative.py#L695-L716)。

- 如果总是提议固定编号 $d$，$q$ 是集中在 $d$ 上的点质量。查表就属于这种情形。即使提议来源是个有完整词表分数的模型，只要固定取最大值，也不能把它的 softmax 当成实际提议概率。
- 若从草稿分布中采样，验证器需要它在所提编号上的概率。拒绝时还要知道其余编号应该扣掉多少。[DraftLogitsCache](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/draft_logits.py#L80-L112)保留应用草稿温度之前的分数。缓存的请求行、草稿步和词表列缺一不可。下一批换序时要从当前请求找到上一轮的缓存行。

[逐项判断](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L695-L737)把均匀随机数 $u$ 引入比较，检查 $\log p(x)>\log u+\log q(x)$。[重采样内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L964-L1028)恢复草稿温度，分别使用两套归一化常数。对 $p(x)>q(x)$ 的列，令 $a=\log p(x)$、$b=\log q(x)$。把 $e^a$ 从差值中提出，得到

$$
e^a-e^b=e^a(1-e^{b-a}).
$$

两侧取对数，右边变为 $a+\log(1-e^{b-a})$。最后一项用 `log1p` 计算。只需要相对分数就能做 Gumbel 采样，公共的 $-\log Z$ 可以略去。确定草稿被拒时，更简单，排除那个编号，在剩下的目标列中采样。通过全部草稿后的额外位置没有对应的提议，直接从目标分布选。

## 逐格核对 GPU 的输出

[程序](../../../../../examples/vllm/generation/verify_gpu.py)给真实 `rejection_sample` 内核一项草稿和一行额外预测。词表宽度 128，首行只有前三个编号可能被选，额外行只允许编号 3。每组 16,384 条，按 $q$ 的比例**准确排定**提议次数，使用不同的请求种子。这样可以单独检查内核如何接受和重新分配已有提议，不混入抽取草稿的频率波动。

[第一组记录](../../../../../examples/vllm/results/generation/kernels.json)中行是提议，列是最终第一项。

| 提议 | 输出 A | 输出 B | 输出 C |
|---|---:|---:|---:|
| A | 4,077 | 2,060 | 2,055 |
| B | 0 | 4,096 | 0 |
| C | 0 | 0 | 4,096 |

直接保留 12,269 次，理论期望为 12,288 次。更有辨识力的是表中的四个零。B、C 被提议时永远保留，所有补偿都来自第一行。再关掉草稿分数缓存，始终提议 A，实测直接保留 4,059 次。若恢复原 $q$，再将目标改成 $(0,1/2,1/2)$，8,192 次 A 提议全部改选，最终没有一个 A。

这些实验检验单个位置。对多步链，每次都要在同一个已经接受的前缀下使用正确的条件分布。首次拒绝后停止沿旧链前进，才可以逐项应用上面的论证。保证的是分布，不能据此要求与逐词解码共享一个种子就逐项相同。按请求分块运行同一个内核，与[改变整段接受规则](../../inference-systems/speculation/coupling.md)也是两个不同问题。这里的证明限于标准逐词验证。
