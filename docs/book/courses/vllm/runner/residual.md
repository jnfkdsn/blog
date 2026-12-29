---
description: 把解码层返回的两个张量还原为数学上的层输出，核对融合归一化、门控前馈和跨层传递的误差。
keywords: Qwen3DecoderLayer、residual、fused add RMSNorm、SwiGLU、gate_up_proj、down_proj
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Residual from './Residual.vue'
</script>

# Qwen3 的残差为何在下一次归一化时才相加

按常见的 Transformer 公式，一层结束时应该得到一个新的隐藏向量。但在 [Qwen3DecoderLayer.forward](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L283-L303) 末尾，返回的是 `hidden_states, residual`。只把第一个返回值与自己写的整层结果相比，会得到很大的误差。即便每一个矩阵乘法都算对了，这种对照也会失败。

## 把层的数学输出拆成主干和增量

设这一层的完整输入为 $x$。令 $A$ 包括注意力和输出投影，$F$ 表示前馈网络。用两个不同的归一化 $N_1,N_2$ 写出通常的预归一化结构。

$$
\begin{aligned}
a&=A(N_1(x)),\\
r&=x+a,\\
f&=F(N_2(r)),\\
y&=r+f.
\end{aligned}
$$

这里有两次“相加后立即归一化”。一次是 $x+a$ 紧接 $N_2$。另一次跨过了层边界，$r+f$ 恰好是下一层 $N_1$ 的输入。两处加法都必须保留相加后的值，因为它还会走下一条残差支路。

vLLM 的这份实现让带残差的 RMSNorm 同时给出归一化结果和加法结果。若把逐元素加法和紧接着的归一化合在一次实现里，内核可以在计算平方和时顺便取得两路输入之和，省去一次独立加法启动和对中间结果的再次读取。要判断某台设备具体用了哪个内核，还需检查运行路径。

<Residual />

首层输入还没有上一层留下的两路张量，代码直接把嵌入当作 $x$ 保留。注意力之后，`post_attention_layernorm` 接受 $a,x$，交出 $N_2(r),r$。接着只对第一项执行前馈。这个函数最后交回的是 $(f,r)$。对每个中间层，只要它入口先把这两项相加，就得到了数学定义里的 $y$。[最后一层之后](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L395-L422)还要由模型末尾的归一化完成一次相加，不能因为没有下一层就漏掉。

## 门控前馈的两半为何不能互换

对 $z=N_2(r)$，[Qwen3MLP](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L77-L111)先做一次宽度为 12288 的投影，前后两半分别是 $g=W_g z$ 与 $u=W_u z$。随后

$$
\begin{aligned}
\operatorname{SiLU}(g)&=g\,\sigma(g),\\
v&=\operatorname{SiLU}(g)\odot u,\\
f&=W_d v.
\end{aligned}
$$

这里按列向量写单个位置。门控乘积宽 6144，降维矩阵 $W_d$ 将它变回 2048 才能与 $r$ 相加。两个输入即使等宽也不对称。取一维 $g=2,u=-1$，正确乘积约为 $-1.762$。把两半装反就变成约 $-0.538$。形状、乘法次数和最终宽度全不变。

## 怎样对齐首层的中间结果

[实验](../../../../../examples/vllm/results/runner/layer.txt)把真实模块输出立刻复制一份，以免后续原地加法改变刚观测到的值。另一路在 CPU 用 FP32 和磁盘权重独立展开首层。取 17 行提示，表中每项用同一节点的误差范数除以参照范数。对矩阵，把所有行一起展平计算。

| 对齐位置 | 比较的数学量 | 相对误差 |
|---|---|---:|
| 输入归一化 | $N_1(x)$ | 0.170% |
| 注意力输出投影 | $a$ | 0.326% |
| 第二次归一化返回的残差 | $r$ | 0.358% |
| 第二次归一化的主输出 | $N_2(r)$ | 0.451% |
| 门控乘积 | $v$ | 0.605% |
| 降维输出 | $f$ | 0.588% |

每一行都包含上游计算的影响，不能把相邻百分数之差当成某个算子引入的误差。若要单独研究最后一个矩阵乘法，最直接的办法是固定它实际收到的 $v$，把同一份输入交给不同形状的矩阵乘法。[第 15 章](./isolate.md)会用它追查一处真实的评分差异。
