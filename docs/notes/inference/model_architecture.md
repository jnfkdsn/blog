---
order: 10
title: LLM 架构基础
updated: 2026-12-14
tags: [llm, inference, transformer]
status: draft
---

# LLM 架构基础

相关路线：[模型与推理系统](/notes/inference/)

## RMSNorm
$$
y = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot g
$$

代码如下：
```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True) + self.eps)
    def forward(self,x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
```

## RoPE

把一个注意力头的向量分成若干对。在位置 $p$，把第 $i$ 对坐标同时旋转角度 $\theta_i=p/10000^{2i/d}$。这里 $d$ 是正偶数，$i$ 从 0 开始。本文采用相邻配对，记 $u=x_{2i}$、$v=x_{2i+1}$。

$$
\begin{aligned}
u' &= u\cos\theta_i-v\sin\theta_i,\\
v' &= u\sin\theta_i+v\cos\theta_i.
\end{aligned}
$$

同一对坐标用同一个角度，展开可得 $u'^2+v'^2=u^2+v^2$。更重要的是，位置 $p$ 的查询和位置 $q$ 的键做内积时，前者的旋转会先被转置。对同一对坐标，有 $R_p^\top R_q=R_{q-p}$。这样内积里就出现了两个位置的相对距离。[RoFormer 第 3.2 节](https://arxiv.org/pdf/2104.09864#page=4)给出了这一构造。

取 $d=4$、$p=1$。两对坐标各用的角度是 1 和 0.01 弧度。查表时要把它们展开成 `[1,1,0.01,0.01]`。若写成 `[1,0.01,1,0.01]`，输入 `[1,0,0,0]` 旋转后前两项成了 $\cos 1$ 和 $\sin 0.01$，长度平方只剩约 0.292。这正好能用来检查代码里的配对。也有实现将前半向量与后半向量配对，角度表、旋转和权重的坐标约定要同时匹配。

下面对 `[批量, 序列, 头数, 头维]` 的查询和键应用旋转，序列从位置 0 开始。头数可以不同，最后一维都为 `dim`。输入和旋转模块放在同一设备上。可对读 [Llama 参考实现中的相邻复数对](https://github.com/meta-llama/llama/blob/main/llama/model.py#L132-L161)。

```python
import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("dim must be a positive even number")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device=None, dtype=None):
        inv = self.inv_freq if device is None else self.inv_freq.to(device)
        positions = torch.arange(seq_len, device=inv.device, dtype=inv.dtype)
        freqs = torch.einsum("i,j->ij", positions, inv)
        emb = freqs.repeat_interleave(2, dim=-1)
        cos = emb.cos()[None, :, None, :]
        sin = emb.sin()[None, :, None, :]
        if dtype is not None:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        return cos, sin


def apply_rotary_pos_emb(q, k, cos, sin):
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin)
```

```python
cos, sin = RotaryEmbedding(4)(2)
x = torch.tensor([1., 0., 0., 0.]).expand(1, 2, 1, 4)
y = apply_rope(x, cos, sin)
torch.testing.assert_close(y.square().sum(-1), x.square().sum(-1))
```

位置 0 的向量不变，位置 1 的前两项约为 0.5403 和 0.8415。逐个生成新 token 时，还得用它在整段序列中的位置。只给新来的一个 token 生成一张从 0 开始的表，会让它永远取到单位旋转。

## kv cache

生成第 4 个 token 时，前 3 个 token 的键和值还可以用吗？在第一层看起来很好解释，最早的输入根本没改。可是第二层的输入来自第一层的注意力。多出一个 token，会不会改变那三行结果？

考虑使用因果掩码的自回归模型。推理时固定权重和旧位置的编码，关闭 dropout，归一化和前馈网络都分别作用在每个位置上。给定一层的输入 $X\in\mathbb R^{T\times d}$，这里把第一个 token 的位置记成 1。先用矩阵乘得到三组向量。

$$
\begin{aligned}
Q&=XW_Q,& q_i&=x_iW_Q,\\
K&=XW_K,& k_i&=x_iW_K,\\
V&=XW_V,& v_i&=x_iW_V.
\end{aligned}
$$

若使用上文的 RoPE，再按各自的位置旋转查询和键。下面用 $q_i,k_i$ 表示最终参与打分的向量。每一行的分数为

$$
\tilde s_{ij}=\frac{q_i k_j^\top}{\sqrt{d_k}}+M_{ij},
$$

其中 $d_k$ 是键的维度。没有掩码时，第 1 行也能看到第 4 行，新的分数会进入旧行的 Softmax 分母。因果掩码把这条路径截断了。

$$
M_{ij} =
\begin{cases}
0,&j\le i,\\
-\infty,&j>i.
\end{cases}
$$

算第 2 行时，末两项都被遮住。指数为零，分母只剩下第 1、2 项。一般来说，

$$
\begin{aligned}
\alpha_{ij}&=\frac{\exp(\tilde s_{ij})}
{\sum_{m=1}^T\exp(\tilde s_{im})},\\
o_i&=\sum_{j=1}^i\alpha_{ij}v_j .
\end{aligned}
$$

于是**旧位置的第一层输出只依赖它自己和前面的 token**。经过逐位置的残差、归一化和前馈计算，第二层看到的旧输入仍然没变。同样的推理可以逐层重复。旧位置的键和值因而可以在各层分别保存，新增的位置只计算自己的投影，再读取前缀的缓存。这就是 KV cache 的依据。

这里说的是数学上的依赖。实际浮点实现更换分块后，末位可能有差异。若改写前缀、改变旧位置使用的旋转角，或者换成允许相互看的双向注意力，就需要重新判断还有哪些缓存可用。缓存如何分配、跨请求共享以及何时释放，见[模型与推理系统](./index.md)。
