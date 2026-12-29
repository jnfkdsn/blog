---
description: 把同一次拒绝交给两种 GPU 输入构造内核，检查词元、隐藏状态、额外槽位和取分行。
keywords: vLLM、EAGLE、MTP、草稿模型、隐藏状态、KV Cache
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import ShiftInputs from './ShiftInputs.vue'
</script>

# 独立草稿模型、EAGLE 与 MTP 如何接续被修正的前缀

历史查找只需记住词元。换成一个学习过语言分布的草稿模型，它自己也有正在推进的状态。上一轮刚把 Germany 改成 France，这个模型怎样接上正确的历史？

先固定上一页[已经发生的事实](../../../../../examples/vllm/results/generation/cities.json)。目标模型本次读了 `[capital, of, Germany]`。它接受了草稿 of，拒绝 Germany，给出 France。前两行的隐藏表示仍然有效，第三行依赖 Germany，已经不能使用。**France 的编号已经知道，目标模型对 France 的隐藏表示还没有算出来。**

## 独立模型从词元恢复自己的历史

独立的小模型有自己的词嵌入、层和 KV。若它的已确认历史停在 capital 前面，要算出 France 后面的新候选，就得把 `capital → of → France` 依次纳入自己的上下文。这三个编号已经知道，可以做一次小段的因果前向。

[StandaloneARSpeculator](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L320-L377)给每条请求额外留一个位置。设目标输入行数为 $q$，有 $r$ 个草稿位置被丢弃。先拷贝前 $q-r$ 个有效输入，再追加目标模型最后选出的编号。扩展段从 $b$ 开始时，第一份新草稿应读的行号为 $b+q-r$。本例 $q=3,r=1,b=0$，取第 2 行。

为什么不直接紧密拼接？每条请求保留 $q+1$ 行，使扩展段起点可以从原来的起点加批内请求序号直接得到。无需先把每条请求的拒绝数送回 CPU 再安排段长。留在后面的行可能写下临时 KV，取分时必须指向有效部分的末行。

## EAGLE 如何利用目标模型已经算出的表示

[EAGLE](https://arxiv.org/abs/2401.15077)提出利用目标模型的特征预测后续特征。只给位置 $t$ 的表示 $h_t$ 会有一个问题。相同的 $h_t$ 可以采到不同的 $x_{t+1}$，从而进入不同的未来。刚刚采到的那个词元正是草稿网络需要的条件。

于是可以给网络一对输入 $(h_t,x_{t+1})$。本例前两行可用的配对分别为

$$
(h_{\text{capital}},\ \text{of}),\qquad
(h_{\text{of}},\ \text{France}) .
$$

第二对已经携带本轮修正。它无需等到目标模型算出 $h_{\text{France}}$。[目标依赖路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L466-L505)把有效编号左移一项，末行补上新选出的编号，配对用的位置仍取自原目标行。首个候选取自 $b+q-r-1$。在未扩展的本例中就是第 1 行。

[EAGLE-3](https://arxiv.org/abs/2503.01840)进一步改变了特征来源和训练目标。看本版[组合特征的分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L142-L172)，收到多层辅助表示时沿特征维拼接，再经模型自己的 `combine_hidden_states`。没有辅助表示时走另一条分支。共同的索引规则不意味着训练目标、层的选取以及输入宽度也都相同。

<ShiftInputs />

## 哪些长度包括被拒绝的位置

[对照程序](../../../../../examples/vllm/generation/shift.py)把实际采集的输入、状态槽、拒绝数和末词元交给两套 `prepare_prefill_inputs`。使用 vLLM 的 GPU 内核，没有装载独立草稿权重。下面是同一条请求的[输出](../../../../../examples/vllm/results/generation/shift.json)，方括号中的位置从零开始。

| 观察量 | 独立模型 | 依赖目标特征 |
|---|---|---|
| 输入编号 | 6722、315、9625、0 | 315、9625、−7 |
| 输入位置 | 10、11、12、13 | 10、11、−7 |
| 供注意力使用的 `seq_lens` | 14 | 13 |
| 用于提议的末行 | 2 | 1 |

−7 是复放前由实验填入的标记，说明内核没有写那个位置。0 是独立模型内核写进剩余槽的值。两者都不属于本轮要继续的有效词元。

还有一处容易被注释误导。[独立模型包装函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L539-L561)的说明把输出长度写成原长度减拒绝数再加一。按此计算会得到 13。[内核真正写入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py#L471-L524)的是原长度加一并受模型长度上限约束，这次为 14。14 描述本次展开的注意力计算，哪一行可以继续提议还要看 `last_token_indices`。这两个量不能互相替代。

## MTP 在哪里使用了同一套输入

多词元预测（MTP）可以把预测更远词元的能力训练在模型自己的附加模块里。以[该版 DeepSeek 的一个实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/deepseek_mtp.py#L108-L139)为例，模块分别归一化新词元嵌入与先前隐藏表示，拼接并投影，再经过预测层。它给词表打分和继续下一深度所用的表示也有区别。[选择预测层的代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/deepseek_mtp.py#L202-L230)按当前步与可用 MTP 层数取余，预测多步并不要求为每一步都配一套不同权重。

[MTPSpeculator](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py#L12-L63)沿用了上述依赖目标特征的输入准备。符合特定配置并具有相应接口的模型，还能在第一步计算稀疏索引，随后只保留各请求有效末行的索引供后续步使用。若取错末行，连选择去读哪些历史都会受到影响。

三条路线的工程差异由此变得具体。查表需要可搜索的词元历史。独立模型需要自己的前向、缓存以及补入修正词元的位置。目标依赖模型还要求能从主干取得恰当的特征，并保证这些特征和已选编号对齐。完整训练原理可对读[特征预测](../../inference-systems/speculation/heads.md)与[多词元预测](../../inference-systems/speculation/mtp.md)。至于这些提议能否保留目标模型的随机分布，关键还在[怎样使用草稿分数](./residual.md)。
