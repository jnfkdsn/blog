---
description: 比较辅助训练和推理起草，在 DeepSeek-V4.1-Flash 的实现中分清五行基础分数、逐项采样与置信估计。
keywords: 多词元预测、MTP、DeepSeek-V3、DSpark、Markov head、条件提议
updated: 2026-12-25
pageClass: compact-tables
---

<script setup>
import MarkovHead from './MarkovHead.vue'
</script>

# 从串接 MTP 到 DSpark 的并行草稿与 Markov 修正

[模型课的多词元预测](../../language-models/prediction/module.md)从训练数据出发。已知正文中第 $t+1$ 个词，就可以把它与主干在 $t$ 的表示融合，训练辅助模块预测第 $t+2$ 个词。线上请求没有标准续写，这个额外输入必须由某个具体的选择提供。

## 串接辅助模块如何起草

设主干读完 $s$，抽到了 $u$。对 [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 这类串接 MTP，第一层辅助模块融合主干表示与 $u$ 的嵌入，给出下一个词 $v$ 的分数。一般的多深度设计还可以把上一深度的表示和选出的 $v$ 送入下一深度。若要这样连续使用，深度之间就有真实的数据依赖。报告中 V3 的训练配置使用一个预测深度。

辅助损失在训练时还能改善主干，即使部署时把辅助模块移除，也保留了这部分训练的影响。若部署时把它拿来起草，模型对 $v$ 的正式判断仍要等主干读过 $u$。主干和辅助模块即使共享了词表投影，输入向量也不同。

## 在 DeepSeek-V4.1-Flash 中找到并行和串行的分界

[技术报告第 2.4.3 节](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf#page=14)描述的 DSpark 使用三个额外的 Transformer 块，滑动窗口为 128，一次产生五个草稿位置的基础分数。它在主干预训练结束后单独引入，后续训练还会继续对齐主干。读[模型源码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1262-L1285)时，变量名 `mtp` 仍在，内部的数据依赖已经变了。

- 主干在进入指定块前取出多流表示，对流求均值，再拼接三个层次。如果沿用[模型课的这份配置](../../language-models/deepseek/generate.md)，层索引为 37、38、39，拼接后是 15360 维。
- `forward_embed` 把已确定的 $u$ 放入第一个位置，其余位置填噪声编号，主干表示另经投影和归一化。初始调用 `start_pos=0` 会更新草稿状态并返回 `None`。
- 后续调用的 [`forward_head`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1131-L1160)先得到五行基础分数，再逐位置读取前一个已选编号，加入一行偏置并采样。输出编号数组的第一列仍是 $u$，后面才是五个提议。

<MarkovHead />

## 用低秩词表偏置修正相邻词的联合概率

固定主干条件和起点，记第 $k$ 个位置的基础分数为向量 $z_k$。Markov 头用前一个词选出低维向量，再投影回词表。用 $x_0=u$，温度取 1，忽略其他处理，可以写为

$$
\begin{aligned}
b_k&=E[x_{k-1}]W,\\
q_k&=\operatorname{softmax}(z_k+b_k).
\end{aligned}
$$

这里 $q_k$ 表示固定前一个选择之后的整行分布。分数矩阵为词表中每一对相邻词给出一种偏好，但用低秩分解避免直接保存整张方阵。图里只看词对的第二项，假设第一项已按均匀分布选出。对第二项使用秩一的例子。上一项为 0 时给两列分别加上 $\log(3)/2$ 与 $-\log(3)/2$，上一项为 1 时对调。即使基础分数完全相同，重复前一项的概率也能从 $1/2$ 提到 $3/4$，恰好恢复上一篇的小例子。若把已知起点固定为 0，连第一项也用这条偏置，00 的概率就会变成 $9/16$。

局限也很具体。仍固定同一份起始条件，若两条草稿历史分别是 00 和 10，两者的最后一个词都是 0。即使真实第三项为 0 的概率分别是 $3/4$ 和 $1/4$，同一行基础分数加同一行偏置也无法区分它们。[分数实验](../../../../../examples/inference-systems/speculation/choices.py)还构造了相反的第三项规律，两种情况下前两个位置的联合分布完全一样。[DSpark 论文](https://arxiv.org/abs/2607.05147)中引入带递推状态的修正头，正是为了让更早的选择也能影响这一行。

## 验证器和调度器各自需要什么

要按概率校正，验证器使用**加过偏置并完成实际采样变换**的 $q_k$。若沿用图中基础分数的 $1/2$，就把实际发生概率为 $3/4$ 的提议当成了另一种抽样。

[置信头](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1092-L1100)把当前隐藏向量与前一个选择的 Markov 嵌入拼接，只为每个位置输出一个线性分数。它经过概率映射和校准后供调度器估计这个位置有多大机会通过。一个标量无法恢复整行词表质量，也不能拿来代替接受公式中的 $q_k(x_k)$。第 45 章会进一步分析，什么时候连拿它决定验证长度也要格外小心。
