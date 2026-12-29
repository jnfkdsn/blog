---
description: 从逐头归一化和成对旋转推导融合的约束，区分不等价的改写与尚未支持的模式。
keywords: vLLM、RMSNorm、RoPE、Qwen3
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import EpsilonPair from './EpsilonPair.vue'
</script>

# QK 归一化和旋转位置编码可以怎样融合

第一层的联合投影已经写出了 $T\times4096$ 个数。等到注意力真正拿到查询和键，中间还要按头归一化，乘权重，按位置旋转。分开执行时，归一化要把结果交给下一次内核调用。如果让处理同一个头的线程一起完成旋转，这份中间结果就有机会始终留在寄存器里。

要做这样的合并，先得给这个内核一份准确的计算定义。

## 归一化跨越一个头，旋转只联系两个坐标

[Qwen3 的注意力前向](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L213-L227)把每行切成 2048、1024、1024 三段。Q 有 16 个头，K 和 V 各有 8 个头。哪两个头在注意力中相遇暂时不用考虑。对 Q 或 K 中任意一个头，取出 $d=128$ 个元素组成 $x$，先计算

$$
\begin{aligned}
 m &= \frac{1}{d}\sum_{j=0}^{d-1}x_j^2,\\
 s(x) &= (\epsilon+m)^{-1/2},\\
 u_j &= s(x)w_jx_j .
\end{aligned}
$$

同一分支的不同头共享长为 128 的权重向量，每个头的 $s(x)$ 却取决于自己的输入。若把 Q 的 2048 列一起求均方根，一个头变大，其余 15 个头的输出也会随之改变。把形状还原成三维在这里有数学意义。

本例使用 NeoX 排列。对位置 $p$ 和 $0\le j<64$，角度为 $\theta_{p,j}$，记 $c=\cos\theta_{p,j}$，$a=\sin\theta_{p,j}$。一对坐标的输出是

$$
\begin{aligned}
 y_j &= c u_j - a u_{j+64},\\
 y_{j+64} &= a u_j + c u_{j+64}.
\end{aligned}
$$

旋转保持平方和，因而在实数运算中，标量 $s$ 可以与旋转交换。逐元素权重一般不可以。取一对输入 $(1,0)$，权重 $(2,3)$，旋转九十度。先乘权重再旋转得到 $(0,2)$，交换后则是 $(0,3)$。合并两个步骤可以省一次中间写入，仍要在恰当的坐标上使用权重。两条分支各有自己的权重，V 直接通过。

## 一个常数引出的两种拒绝

[替换算子](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L154-L181)只接收一个 $\epsilon$。设每个输入分量都是 $10^{-3}$，权重为 1，位置取零。此时输出为 $1/\sqrt{1+10^6\epsilon}$。若两支分别用 $10^{-6}$ 和 $10^{-5}$，即便输入完全相同，结果也应为 $1/\sqrt{2}$ 和 $1/\sqrt{11}$。单独保留任一常数都会改变另一个分支。

<EpsilonPair />

把两支都换成 $2\times10^{-6}$，共享常数的困难消失了。仍然没有匹配。查看[模式注册](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L205-L269)，循环只枚举 $10^{-5}$ 和 $10^{-6}$。它还要从模型发现注意力层，按头宽、Q 头数和 KV 头数构造模板，区分旋转排列和实现形式，并检查数据类型与支持的头宽。仅凭匹配数为零无法判断改写到底能否成立。

## 在可控的子图上检验这条规则

[实验](../../../../../examples/vllm/compile/upstream.py)沿用[上游测试模型](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/compile/passes/test_qk_norm_rope_fusion.py#L70-L117)，固定五个位置和随机的联合投影结果，给两份归一化权重不同的值。每组各跑一次有、无目标 Pass 的计算。控制组具有完全相同的 $\epsilon$ 且取值已注册，匹配一次。[实测 Q、K 的最大绝对差均为 0.015625](../../../../../examples/vllm/results/compile/upstream.json)，V 与原始切片逐项相同。另外两组均未匹配，两条路径也都得到相同的数值。

前面的等式用实数表述。原程序若把归一化结果先写成 BF16，融合程序若在旋转前多保留一些低位，两者就允许出现这种差异。要知道完整模型实际发生了什么，得先确认[真正交给 Pass 的图长什么样](./heads.md)。
