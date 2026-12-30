---
description: 从非线性对切分的限制推导 SwiGLU 的通道分工，追到 Megatron Core 的列并行、行并行和偏置处理。
keywords: TP、张量并行、SwiGLU、Megatron Core、ColumnParallelLinear、RowParallelLinear、残差
updated: 2026-12-31
pageClass: compact-tables
---

<script setup>
import DownSum from "./DownSum.vue"
</script>

# 门控前馈怎样把三次投影连成一次归约

在一层前馈网络里，先用矩阵把隐藏向量扩展到更宽的空间，做非线性变换，再投影回来。若每次矩阵乘完都先还原一份完整输出，最宽的那个中间张量就需要在进程间流动。实际上，这一整段里最适合留在各进程内部的，恰好是它。

## 非线性决定了第一刀切在哪里

把前馈简化成 $Y=\phi(XA)D$，$\phi$ 对每个数单独作用。若第一次乘法沿收缩下标切开，得到两份部分和 $P_0,P_1$，要算的是 $\phi(P_0+P_1)$。即便只用 ReLU，两个贡献分别为 $-3$ 和 $2$，先相加再激活得到 0，先激活再相加却得到 2。这个切法要求在激活以前就合并贡献。

沿 $A$ 的**输出列**切开就不同了。每个进程有完整的 $X$，局部点积已算完。激活可以作用在各自的列上。第二次投影的输入正好按这些列分片，把 $D$ 的对应行交给原进程，连中间向量都不用搬。直到第二次乘法得到对同一输出的两份贡献，才需要把它们相加。

这就是 [Megatron-LM 图 3a 和式 1–3](https://arxiv.org/pdf/1909.08053v4#page=4) 中两次矩阵乘的配合。论文讨论 GeLU。把这个思路用到现代模型，还要处理两路并行投影之间的乘法。

## 门和被调节的通道必须配对

设一批 $m$ 行隐藏状态 $X$ 的宽度是 $h$，令 $U$ 为归一化后的输入。门控矩阵 $G$ 和上投影 $A$ 都是 $h\times f$，下投影 $D$ 是 $f\times h$。不含偏置的 SwiGLU 前馈和残差可以写成

$$
\begin{aligned}
Z&=\operatorname{SiLU}(UG)\odot(UA),\\
Y&=X+ZD.
\end{aligned}
$$

这里 $\operatorname{SiLU}(t)=t/(1+e^{-t})$，$\odot$ 表示相同下标相乘。给秩 $r$ 一组中间通道 $J_r$。若门控使用通道 7，上投影却给它配了通道 8，即使两块矩阵形状一样，这一项也已经变了。将 $G$ 和 $A$ 都按同一组 $J_r$ 和相同局部顺序取列，所得的两块记成 $G_r$ 和 $A_r$。此时才有

$$
\begin{aligned}
Z_r&=\operatorname{SiLU}(UG_r)\odot(UA_r)\\
   &=Z[:,J_r].
\end{aligned}
$$

对某个输出坐标展开下投影。先写秩 $r$ 的局部贡献，再把同一坐标的贡献合起来。

$$
\begin{aligned}
P^{(r)}_{ij}&=\sum_{k\in J_r}(Z_r)_{i,\ell_r(k)}D_{kj},\\
Y_{ij}&=X_{ij}+\sum_r P^{(r)}_{ij}.
\end{aligned}
$$

$\ell_r(k)$ 表示全局通道 $k$ 在本地的编号。这里不要求每人拿同样多的通道，甚至允许两人各取奇数列或偶数列。需要的是每个 $k$ 恰好被计入一次，三张权重表在本地也都认得它。

<DownSum />

## 一次相加里只能出现一份残差

[小模型的记录](../../../../../examples/distributed-inference/results/fixture.json)给出了第一层前馈最后一行的八个输出。取第一个坐标。秩 0 的贡献是 $-0.011232$，秩 1 是 $0.093409$。两人都能读到残差 $0.787478$。正确的结果约为 $0.869655$。若两人都把残差加进自己的贡献再做 AllReduce，就会多出整整一份残差。两个进程依然会彼此同意。

偏置也要按下标判断。门控投影的偏置有 $f$ 项，每人只加所持通道的那一段。下投影的偏置有 $h$ 项，若两人各加一遍，归约后每项都会出现两次。[整数实验](../../../../../examples/distributed-inference/results/layout.json)中 $(-5,12)$ 加 $(1,-2)$ 应当得到 $(-4,10)$，程序故意在两边先加，得到 $(-3,8)$。Qwen3 这段前馈本身没有偏置，用这组整数能单独检查有偏置的情形。

## 分片要查覆盖，残差要查副本

再看[小模型的回读程序](../../../../../examples/distributed-inference/read.py)。声明的分界在通道 6，两边应当覆盖 $[0,6)$ 和 $[6,12)$。光数通道总数不够。假如右边把整个区间左移一格，宽度仍为 6，却会重复使用通道 5，遗漏通道 11。

残差正相反。写作 $x_0,x_1$ 是为了标出它们来自两份记录。这一层的两侧已经拿到了同一份注意力归约结果，又加上了相同的输入，应该有 $x_0=x_1$。核对完副本，还要分别用各自的 $x_r$ 和两份局部贡献 $p_0,p_1$ 检查 $x_r+(p_0+p_1)$。如果只用左边的残差重算两次，即使右边记录的残差变了，也可能看不出来。这里检查的是首层末行记录的内部关系。两边一起装错权重时，还要靠[独算参照](./audit.md)检查。

## 在实现中认出列并行与行并行

[列并行层的末尾](https://github.com/NVIDIA/Megatron-LM/blob/c9d54107881150a216deb1bdf54d0f3e1686aa56/megatron/core/tensor_parallel/layers.py#L1437-L1451)会根据 `gather_output` 决定是否收集完整输出。保留局部列时，下一层必须按相同顺序消费它们。[行并行层](https://github.com/NVIDIA/Megatron-LM/blob/c9d54107881150a216deb1bdf54d0f3e1686aa56/megatron/core/tensor_parallel/layers.py#L1730-L1763)计算局部乘积时传入 `bias=None`。普通路径归约后再加偏置，或把偏置留给调用者做融合。序列并行路径把结果按行分发，专家通信还有单独的分支。

“列并行”和“行并行”描述的是 $Y=XW$ 中的数学权重。PyTorch 的 `linear(x, weight)` 实际乘 `weight.T`。所以本课[装载代码](../../../../../examples/distributed-inference/weights.py)给 `gate_proj`、`up_proj` 标的是文件轴 0，给 `down_proj` 标的是轴 1。若照着英文类名在文件上切，恰好会把方向弄反。
