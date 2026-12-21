---
updated: 2026-12-22
description: 对照原始配置、检查点文件头和 Transformers 的文本模型类，找出逐层嵌入、KV 来源与共享层前馈宽度。
keywords: Gemma 4 E2B、逐层嵌入、PLE、KV 共享、参数计数、检查点
pageClass: compact-tables
---

# 从权重文件到执行图，哪些层真正生成 KV

上一节的配置来自 [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/config.json)。取出 `text_config`，隐去类别名、数据类型和四个不参与当前结构的空字段，其余取值保持原样。以下只研究语言模型部分，不计视觉和音频编码器。

第一条证据就很容易把人引向错误的结论。[检查点文件头](https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/model.safetensors)在第 15、16 层乃至第 34 层都列出了 `k_proj.weight` 和 `v_proj.weight`。照此推断，每一层都有自己的 KV。打开 [Transformers 5.8.1 的注意力构造函数](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1164-L1210)，第 15 层却连这两个模块都没有创建。

要解开这个矛盾，需要先看一行输入到底怎样经过这些层。

## 同一个词元产生残差输入和 35 份逐层输入

主词表形状为 $262144\times1536$。按编号查出的向量乘 $\sqrt{1536}$，记作 $x$。它给第一层提供残差流的起点。

在另一条路径上，同一个编号还用来索引[逐层嵌入表](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1577-L1608)（per-layer embeddings，PLE）。这张表一行有 $35\times256=8960$ 个元素。取出一行后乘 $\sqrt{256}$，再切成 35 段。把给第 $i$ 层的一段记为 $e_i$。模型执行到第 20 层时，拿到的是第 20 段，不必把编号重新送入一整套嵌入网络。

还有一条容易漏掉的支路。模型把主输入 $x$ 投影到 8,960 维，缩放后也切成 35 段。第 $i$ 段做 RMSNorm，再与 $e_i$ 合并。[这段实现](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1748-L1787)对应

$$
\begin{aligned}
u_i &= (Wx/\sqrt{1536})_i,\\
s_i &= \big(\operatorname{RMSNorm}(u_i)+e_i\big)/\sqrt2 .
\end{aligned}
$$

下标 $i$ 取出连续的 256 个元素。这里 $x$ 是当前编号的初始嵌入，尚未经过文本自注意力。因此纯文本中同一个编号出现在两处，即使上下文不同，预备好的 $s_i$ 也一样。**同一个词在不同上下文中，层内使用这份输入的方式仍然可以不同。**

具体看[层尾的门控](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1392-L1438)。注意力和前馈分别更新残差流之后，设当前位置的表示为 $r$。本层从 $r$ 投影出 256 维的门，经过 GELU 后逐元素乘 $s_i$。结果再投影回 1,536 维、归一化、加回 $r$，最后乘本层的标量。门取决于已经读过上下文的 $r$。这样，输入的词元身份沿很短的路径抵达深层，深层又能按上下文调整这条路径的作用。

## 第 15 层的查询读第 13 层的键和值

这份配置的共享起点为 $35-20=15$。沿着[前向计算](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1221-L1253)追到这条边界，会发现两种历史各有一个来源。

| 层号 | 产生本层查询 | 本次注意力读谁的 KV | 向持续缓存追加 |
|---|---|---|---|
| 0–12 | 是 | 各自这一层 | 各自追加 |
| 13，局部 | 是 | 13，也供后面的局部层使用 | 13 |
| 14，全局 | 是 | 14，也供后面的全局层使用 | 14 |
| 15–18 及此后的局部层 | 是 | 13 | 无 |
| 19、24、29、34 | 是 | 14 | 无 |

前 15 层从自己的输入分别做 K 和 V 投影。K 经过归一化和旋转位置编码，V 经过不带可学习缩放的归一化。第 13 层是这段中最后一个局部层，第 14 层是最后一个全局层。它们在更新缓存之后，把**本次注意力要用的完整键和值**按类型放进 `shared_kv_states`。

从第 15 层开始，每层依然从自己的输入投影 Q，做查询归一化和位置旋转。到了取 KV 的地方，它们按类型读出前面存好的张量。既没有轮流选来源，也没有用自己的隐藏表示再做一次 K、V 投影。第 15 层和第 16 层面对同一组键，查询已经变了，所以算出的注意力权重仍可不同。

残差流继续经过全部 35 层。[前馈模块](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1054-L1065)还有一处关联。这里启用了 `use_double_wide_mlp`，只有共享层把中间宽度从 6,144 加倍到 12,288。最后经过模型末端的归一化，以主词表权重给各个编号打分。[输出端](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1854-L1860)还会将原始分数 $z$ 变成 $30\tanh(z/30)$。共享 KV 没有把后 20 层的计算折叠成两层。

## 逐张矩阵核对参数量

令残差宽度 $d=1536$、查询头数 $a=8$、逐层输入宽度 $p=256$。当前头宽 $h$ 在局部层取 256，在全局层取 512。前馈宽度 $f$ 由所在层是否共享决定。单层的参数可以按作用逐项相加。

| 位置 | 元素数 | 说明 |
|---|---:|---|
| Q、O 和查询归一化 | $2ahd+h$ | 同一套归一化缩放用于各头 |
| K、V 和键归一化 | $2hd+h$ | 只在前 15 层计入，每层一个 KV 头 |
| 门控前馈 | $3df$ | 两张升维，一张降维 |
| 逐层输入门和投影 | $2dp$ | 先从 $d$ 到 $p$，再返回 |
| 残差各支路的归一化 | $5d$ | 注意力前后、前馈前后、逐层输入投影后 |

层外还要加上主词表 402,653,184 个、逐层嵌入表 2,348,810,240 个、生成 35 份输入的投影 13,762,560 个，以及投影和模型末端两次归一化的 $p+d$ 个。输出与输入的主词表绑在一起，只存一次。

[形状复算](../../../../../examples/language-models/research/map_layers.py)与[原始类的逐项对照](../../../../../examples/language-models/research/reference.py)都得到 **505 个不同的参数张量，共 4,628,569,344 个标量**。对照在 PyTorch 的 `meta` 设备上按原尺寸构造，只创建形状和参数关系，不需要把几十亿个数读进内存。

这也能解释名称中的 E2B。[技术报告第 2 页](https://arxiv.org/pdf/2607.02770v2#page=2)把逐层嵌入单独列出，并给出约 23 亿的有效规模。扣掉那张大表后，刚才的计数剩约 22.80 亿。每个词元只查其中一行，存放整张表和为一个词元执行乘法是两笔不同的成本。若要估计训练 FLOPs，仍需回到[第 43 章的调用清单](./cost.md)，把各层读历史的工作也算进去。

## 文件头多出的 95 个张量从哪里来

[文件头核对结果](../../../../../examples/language-models/research/results/map.txt)显示，`model.language_model.` 下共有 600 个 BF16 张量，4,647,449,891 个元素。把名字与上面的参数表逐个相减，差异恰好分成两组。

- 35 个 `layer_scalar`。每层一个。这些标量参与前向，在参考类中以缓冲区注册，不出现在 `named_parameters()` 里。
- 20 组 `k_proj`、`v_proj` 和 `k_norm`。共享层中有 16 层局部、4 层全局，16 个局部头和 4 个全局头的维度合计 6,144。每一维有两个长度为 $d$ 的投影向量和一个缩放系数，共计 $(2d+1)\times6144$ 个元素，即 18,880,512 个。

加上这两组，文件和参数表就对齐了。[模型初始化代码](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/gemma4/modeling_gemma4.py#L1610-L1616)专门列出了加载时可忽略的共享层键值相关名字。文件头能证明张量被保存、形状如何，无法单独证明哪一次前向读取了它，也看不出这些额外张量里填的是什么数。

现在可以预测，正常的增量执行应当只有 15 组独立的 KV 历史。还有一个细节需要真正运行。第 13 层把窗口外的旧位置移出缓存时，第 15 层还没开始执行。如果第 15 层这次仍要用其中一行，它从哪里读？
