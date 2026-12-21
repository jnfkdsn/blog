---
updated: 2026-12-21
description: 从 88 层的真实配置和矩阵形状确定打分、缩维、专家混合和升维的先后次序，复算同一对输入的前两层。
keywords: Nemotron 3 Super、Mamba-2、LatentMoE、ReLU²、路由偏置、共享专家
pageClass: compact-tables
---

# Nemotron 3 Super 的 Mamba-2 与 LatentMoE

把[同样的两句话](./qwen.md)交给 Nemotron 3 Super。它的第一处专家层有 512 位候选，每次选择 22 位。每位路由专家只接收 1024 维向量，而历史更新刚刚给出了 4096 维的残差。

这里有两种可能的设计。先压到 1024 维，再由压缩向量同时决定专家名单与专家输出。或者先在 4096 维上打分，只把专家需要处理的数据压缩。两种设计都可以笼统地画成“降维、路由、专家、升维”。决定两者差异的证据藏在路由矩阵的第二个维度里。

## 层表中的 Mamba-2、专家与全注意力

[配置的 hybrid_override_pattern](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/config.json)开头是 `MEMEMEM*E`。每个字符都对应一次先归一化、再把模块输出加回输入的残差更新。主干共 40 个 M、40 个 E、8 个星号。还有一段单独记录的预测头模式，本次不计入主干。

- M 是 Mamba-2，保留短卷积历史和递推状态。
- E 是专家层，利用已有表示选择前馈变换。
- 星号是全注意力，32 个查询头共用 2 个 KV 头，头宽为 128。它出现在第 7、16、25、36、47、58、69、78 层，间隔并不固定。

第 0 层 M 的真实输入投影有 18560 行。把输出宽度分开，8192 项是门，10240 项进入短卷积，最后 128 项产生各头步长。卷积输出再分成宽 8192 的内容和两组各宽 1024 的写入、读出系数。

将内容分成 128 个头，每头 64 维。读写系数只有 8 组，每组 128 维，相邻 16 个头共享一组系数，但各头仍保存自己的矩阵。沿用 [Mamba-2 的状态方程](../recurrence/duality.md)，一头的更新为

$$
\begin{aligned}
S_t&=a_t S_{t-1}+\Delta_t v_t b_t^\top,\\
o_t&=S_t c_t+D v_t.
\end{aligned}
$$

这里按实现的存储方向记 $S_t=H_t^\top$。第 26 章 $H_t$ 的行是 $N=128$ 个状态坐标，列是 $P=64$ 个内容通道。转置后的 $S_t$ 为 $64\times128$，因此读出写作 $S_tc_t$，写入使用 $\Delta_t v_t b_t^\top$。$a_t=\exp(-\exp(A_{\log})\Delta_t)$，$D$ 是本头的直通系数。这里按[发布的 torch_forward](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/modeling_nemotron_h.py#L535-L725)对带偏置的步长投影做 Softplus，再设下限 0.001。

合并各头后先乘 SiLU 门，再按 8 组做 RMSNorm，投影回 4096 维并加上输入。这个门与 Qwen 递推层中先归一化再乘的门次序不同。第 1 层 E 对新的残差 $h$ 再做自己的归一化，得到 $x$。

## 路由器与共享专家都读取完整的 4096 维

检查[本次用到的权重清单](../../../../../examples/language-models/experts/n.json)。以下矩阵按“输出维数 × 输入维数”列出，省略共同的 `layers.1.mixer` 前缀。

| 权重 | 形状 |
|---|---|
| `gate.weight` | $512\times4096$ |
| `fc1_latent_proj.weight` | $1024\times4096$ |
| 路由专家的 `up_proj` | $2688\times1024$ |
| 路由专家的 `down_proj` | $1024\times2688$ |
| `fc2_latent_proj.weight` | $4096\times1024$ |
| 共享专家的 `up_proj` | $5376\times4096$ |
| 共享专家的 `down_proj` | $4096\times5376$ |

第一行已经排除了“把 1024 维向量直接交给打分矩阵”的读法。这里的 `gate` 和 `fc1_latent_proj` 都取 $x$ 为输入，二者之间没有数据依赖。共享专家也单独读取 $x$。

[路由器实现](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/modeling_nemotron_h.py#L968-L1054)计算 $s=\sigma(Rx)$，把专家偏置 $b$ 加到 $s$ 上，按 $s+b$ 选前 22 位。配置里很相似的两个字段容易读反。`n_groups=8` 属于 Mamba 的读写系数。路由器这里用的是 `n_group=1` 且 `topk_group=1`，没有先排除任何候选组。

混合时按[原始分数](./balance.md)归一化，再整体乘 5，

$$
w_i=5\,\frac{s_i}{\sum_{j\in S}s_j}.
$$

France 句选中的专家 69，原始分数约 0.34433，加偏置后的优先级约 $-0.51891$，实际混合系数约 0.28014。优先级为负完全允许，它只参与比较。把偏置去掉重新排名，两句末行各自会与实际选择相差 2 位和 3 位。

## 缩维一次，混合后再升维一次

记两张公共投影为 $P,Q$。单个路由专家用 ReLU 的逐元素平方，只有两张投影矩阵，

$$
\begin{aligned}
u&=Px,\\
E_i(u)&=D_i\big[\operatorname{ReLU}(U_i u)^2\big],\\
y&=Q\left(\sum_{i\in S}w_i E_i(u)\right).
\end{aligned}
$$

共享专家 $B$ 使用相同的非线性，宽度见上表。[这一层](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/modeling_nemotron_h.py#L844-L966)直接返回到残差 $h'=h+B(x)+y$。共享分支没有上一节那道独立的标量门，也不参与 22 项的归一化。

所有路由专家都共用同一个无偏置线性升维 $Q$。将它移入求和，数学结果相同，但每行要做 22 次升维。用实际的 France 末行按两种顺序计算，路由输出的相对二范数差为 $3.91\times10^{-7}$。若每位专家都有独立的 $Q_i$，就不能这样提取公因子。若共用的是带偏置的映射，还要考虑权重之和为 5 会让偏置重复计入。

## 两句输入换掉了哪几位专家

[实验记录](../../../../../examples/language-models/experts/results/n.txt)中，France 句和 Japan 句的末行卷积结果仍完全相同。进入路由器时，两行的距离约为 0.253。两份名单共享 20 位，France 独有 465 和 171，Japan 独有 97 和 6。

France 句第 22 和 23 名的优先级相差约 $6.5\times10^{-5}$。打分权重在文件里已经是 BF16。保持八行输入的形状不变，只把路由输入舍入到 BF16 再转回 FP32，France 句的间隔缩到约 $4.0\times10^{-5}$，两条末行的选择都保留了下来。这个局部试验没有改变前面的 Mamba 计算、Sigmoid 的精度或矩阵累加方式，不能保证换一套设备内核仍选同一组。

最醒目的变化却是路由输出的长度从 0.00706 增到 0.11634。专家输入变了，分数变了，名单也变了。下一篇先沿[八个位置](./propagation.md)查明历史差异怎样到达路由器。再把两个输入的计算[交叉组合](./intervention.md)，看看只换一项时路由输出会改变多少。
