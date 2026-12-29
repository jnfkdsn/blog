---
description: 用同一份权重独立复算首层，从 RMSNorm、分组查询和 RoPE 推到解码时对 18 个位置的真实读取。
keywords: Qwen3Attention、GQA、RMSNorm、RoPE、KV Cache、增量解码
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Head from './Head.vue'
</script>

# 首层注意力怎样生成、写入和再次读取 Qwen3 的键值

这里换用[第一专题的输入 B](../../../../../examples/vllm/entry/prompts.json)，共 17 项。前一章用于测试分块的 B 有 55 项，两次实验的请求名只在各自运行中有效。第一次前向生成 12095，第二次把 12095 作为位置 17 的输入。这一行要读到的旧键，正好是上一次前向留下的 17 项。对一个推理引擎来说，这比只比较两次最终词元多提供了一个检验机会。**可以同时算出前文该是什么，查到实际存的是什么，再检查下一步读出来算得怎样。**

## 模型只收到词元和位置，注意力到哪里找块表

在这条纯文本单卡路径，模型运行器把[模型输入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2201-L2210)和注意力需要的上下文分开传递。词元编号和位置作为参数给模型。块表、有效长度等交给[元数据构造路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2140-L2166)，模型运行器在[调用模型的作用域内](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2257-L2289)设置前向上下文，其中还有按层名组织的写槽。

因此阅读模型代码时，可以沿两条线追踪同一行。嵌入、归一化和线性层只操作当前行的向量。到了注意力，通用层借助层名取回这一批的元数据和本层缓存，分段边界才真正参与跨位置计算。下一层仍然使用这份批次边界，键值换成下一层自己的内容。

## 从输入嵌入到按头归一化

词元表有 151936 行，每行宽 2048。[第一次查表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L371-L392)得到 $17\times2048$ 个数。首层先逐行做 RMSNorm。对长度为 $d$ 的向量 $x$，记这一层的可学习缩放向量为 $g$，

$$
\begin{aligned}
s&=\frac{1}{d}\sum_{j=1}^{d}x_j^2+10^{-6},\\
N_g(x)&=(g\odot x)/\sqrt{s}.
\end{aligned}
$$

先取 $d=2048$。把结果送进融合投影后，Q 按每头 128 维分成 16 份，K 和 V 各分成 8 份。[Qwen3 还对 Q 和 K 做一次 RMSNorm](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L213-L228)，此时 $d=128$。同一类头共享这 128 项缩放权重，每个头用自己的均方值。把所有 Q 头合起来只算一次均方，会让一个头的幅度改变另一个头的结果。V 直接留给后面的加权和。

## 位置如何写进键，为什么可以保留旧键

这份配置使用分半配对的旋转。每头把分量 $j$ 与 $j+64$ 配对，$j=0,\ldots,63$。在逻辑位置 $p$，旋转角为 $p(10^6)^{-j/64}$。设 $R_p$ 是这些二维旋转组成的矩阵。旋转后的两个向量做内积有

$$
(R_p q)^\mathsf T (R_s k)=q^\mathsf T R_{s-p} k.
$$

原因是每一对上的转置把角度取反，两次旋转相加。键写入时只需知道自己的位置 $s$。下次查询移到 $p+1$，新的相对角度由新查询与旧键做内积自然产生。只要位置规则不变，缓存就可以直接保存旋转后的 K 和未旋转的 V。把一页搬到别的物理地址也无须重新旋转它。

[读者程序](../../../../../examples/vllm/runner/layer.py)有意在首层注意力入口截取 Q、K。`get_rope` 会[按配置缓存模块](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/rotary_embedding/__init__.py#L61-L71)。实测 28 层拿到了同一个旋转模块。若仅在 `layers[0].self_attn.rotary_emb` 上注册一个钩子，每次都覆盖变量，最后保存的是末层结果。核对一个中间张量之前，先确认它属于哪一次调用。

## 用写入的页重新计算一个查询

查询头 $h$ 使用键值头 $g=\lfloor h/2\rfloor$。单独取第二次前向的头 0，读到的物理槽为 16 至 33。前 17 项由第一轮写入，最后一项来自刚输入的 12095。按逻辑次序把每个位置的键与查询做内积。把 18 个缩放分数组成的向量记为 $a$，再求权重 $w$ 和加权和

$$
\begin{aligned}
a_s&=\frac{q_{17,0}^\mathsf T k_{s,0}}{\sqrt{128}},\\
w&=\operatorname{softmax}(a),\\
c_{17,0}&=\sum_{s=0}^{17}w_s v_{s,0}.
\end{aligned}
$$

<Head />

图中的权重由回读的 BF16 向量转成 FP32 后重新计算。第二轮位置 13 的权重约 0.858，这一行只可能来自旧页。若解码时只给模型当前的键值，头 0 就只能返回位置 17 的 V。

同一程序先逐元素检查新写的 K、V 与注意力输入相等，再用**实际保存的历史**重算全部 16 个头。第二轮与后端返回的 2048 个分量相比，最大绝对差约 0.00280。还有一条独立计算路径，从磁盘五段权重等原始参数出发，每轮都重新处理完整序列，连旧项也重新做投影和旋转。第二轮的末行上下文与这条 FP32 参照的最大绝对差约 0.00392。[两组误差](../../../../../examples/vllm/results/runner/layer.txt)回答不同问题。前者固定实际操作数，后者还包含上游表示和计算精度的差别。
