---
description: 沿 vLLM 0.11.2 SSD 的五段前向追踪步长、块摘要、出口和读出，定位状态类型与尾部错误，并对照卷积历史。
keywords: vLLM、Mamba-2、状态传播、Triton、短卷积、BF16
updated: 2026-12-27
pageClass: compact-tables
---

# vLLM 的 SSD 内核怎样传递状态

从 [`mamba_chunk_scan_combined_varlen`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/mamba/ops/ssd_combined.py#L90-L214) 向里读。输入 `x` 为 $T\times H\times P$，`B,C` 为 $T\times G\times N$。实验中有 8 个头，每 4 个相邻头共用一组写入和读出向量，故 $G=2$。$P=N=64$。入口状态按请求、头、通道、状态分量排列。先把上节三条请求的六块表放在手边。

## 输入变成块摘要，尾部的步长在哪里清零

前两段位于 [`ssd_chunk_state.py`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/mamba/ops/ssd_chunk_state.py#L77-L111)。`_chunk_cumsum_fwd` 对每行原始步长参数做可选偏置、softplus 和范围限制。实验打开 softplus，参照也只做一次。记处理后的结果为 $\Delta_i$。随后沿块内时间求

$$
s_i=\sum_{r=1}^i A\Delta_r .
$$

入口贡献的系数是 $\exp(s_i)$，第 $j$ 行传播到 $i$ 的系数是 $\exp(s_i-s_j)$。填充处必须在 softplus **之后**把 $\Delta$ 清零。若只把输入补零，$\operatorname{softplus}(0)=\log 2$，一行短块后面就会凭空多出 63 步衰减。

`_chunk_state_fwd` 用末槽 $s_M$ 与各行 $s_j$ 的差，把 $x_j$ 和 $b_j$ 的外积按 $\Delta_j\exp(s_M-s_j)$ 加权累加成 $J$。无效步长已经清零，所以可以统一访问末槽。此时数组里每块有一份 FP32 矩阵，尚未叠加任何入口历史。

## 传播内核沿哪条轴串行

[`_state_passing_fwd_kernel`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/mamba/ops/ssd_state_passing.py#L56-L104) 把 $P,N$ 展成一条轴。一个程序选择一个头和其中一段状态分量，在循环里处理整张块表。等价的核心计算如下，$s$ 取每块的末槽。

```python
for c in range(nchunks):
    r = seq_idx[c]
    if c == 0 or r != previous:
        state = initial[r]       # 当前程序负责的切片，未给初态时用零
    state = exp(s[c]) * state + J[c]
    exits[c] = state
    previous = r
```

每个线程块留住自己的切片，更新不需要邻近状态分量。因而可以把头和宽度铺开，不必为了压短这条循环再做一棵跨块前缀树。块数增加，**这个实现**每个程序的循环也会变长。即使相邻请求互不依赖，它仍按块表依次走，只在请求切换时重新加载。

注意存入 `exits[c]` 的是更新**之后**的状态。计算块 4 的输出要用出口 3，计算块 3 却不能用出口 2，因为那里存的是乙的末态。程序用 `last_chunk_indices` 从全部出口中收集请求末态。[实验](../../../../../examples/inference-kernels/scan/ssd_device.py)分别调用返回所有出口和只返回请求末态两种模式。两次调用复用输出缓冲，必须先复制第一份结果，再检查逐行输出相等、末态与对应块出口相等。再单独改变甲的初态，甲的输出变化，乙、丙的输出和末态逐元素相等。

## 输出内核为何还要判断一次请求边界

第四段[按组计算 $CB^\top$](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/mamba/ops/ssd_bmm.py#L165-L184)，分配形状为块数、组数、块长、块长的 FP32 数组。第五段 [`_chunk_scan_fwd`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/mamba/ops/ssd_chunk_scan.py#L155-L305) 先决定读谁的状态，再得到

$$
y_i=\exp(s_i)H^{\rm in}c_i+
\sum_{j\le i}(c_i^\top b_j)\exp(s_i-s_j)\Delta_j x_j .
$$

这里初态判断和传播阶段的重置都不能少。只重置传播，当前块仍可能读错入口。只改输出，当前块可能看起来正确，但交给下一块的状态已经被污染。

实现中第一项将状态块转成 $C$ 的类型再做点积。第二项按行块限制循环上界，最后一片仍须逐元素清除未来位置，再把系数转成 $x$ 的类型。两项在同一次输出计算中累加。因此选择 FP32 的出口缓冲，并不会让读出也全程以 FP32 相乘。

在当前 Triton 3.5.0 环境里还有一个具体限制。内核在初态指针和前块出口指针间选择，若前者指向 FP32、后者指向 BF16，本次编译在这处分支合流时报类型不匹配。程序让两者同类型。三条请求、块长 64 时，两者都用 FP32，末态相对二范数差约 0.166%。两者都用 BF16，约 0.235%。对照共同的 FP64 逐步参照，后一项同时包含初态舍入，不能全算到存出口上。

## 缩短传播链也会扩大局部矩阵

固定 4,096 行，以拼接网格制表。一次给一条长请求，另一次给 63 条各 65 行加一条 1 行。输入总量不变，后者多了初态、分段和末态收集。每个格子给出两个独立进程的中位数，单位为微秒。

| 请求数 | 块长 64，块数与耗时 | 块长 128，块数与耗时 |
|---:|---|---|
| 1 | 64 块，161 / 459 | 32 块，169 / 546 |
| 64 | 127 块，491 / 880 | 95 块，584 / 1,144 |

[第一份原始样本](../../../../../examples/inference-kernels/scan/results/ssd.json)与[复测](../../../../../examples/inference-kernels/scan/results/ssd-again.json)的每轮都交错执行四种形状。复测进程里四种形状一起变慢。单条长请求、块长 64 的样本从 151 到 469 微秒都有，不能把两次中位数的差解释成算法变化。保留[加入输出副本核对之前的两轮计时](../../../../../examples/inference-kernels/scan/results/ssd-first.json)，它们使用相同的计时区间。在单条长请求上，64 与 128 的中位数分别是 162 对 160 和 169 对 174，快慢次序曾经反转。64 条请求时，块长翻倍只少了 32 个块，每组方阵元素却从 $127\times64^2$ 增到 $95\times128^2$，约为原来的三倍。四个进程里，这一组都是更少的块用时更长。若只关心边界表本身的代价，应回到上一节固定请求和初态的比较。

## 继续输入时，卷积也需要自己的历史

这五段从已经准备好的输入开始。完整的 Mamba-2 层还会先做因果卷积。宽度为 4 时，第一个新位置的卷积依赖前三个旧位置的卷积输入和当前位置。再来三行，直接使用的旧输入就全部离开窗口了。递推状态里的影响会不会也同时消失？

用 [ssd.py](../../../../../examples/inference-kernels/scan/ssd.py) 给离散写入加一条宽度 4 的短卷积，保留同一份固定读写系数。在第 37 行后切开，保留状态矩阵，故意丢弃卷积历史。第 4 个新位置已经能精确复原卷积值，但读出的最大分量差仍约 1.12。这里恰好可以定位到单独一次写入。程序给续写第 3 步设置了零衰减（`a[39]=0`），前两次错写都被清空了。但第 3 步的卷积还读到一个丢失的旧位置，它自己的写入依然有错。单独保留这次错误，就足以重现第 4 步的差异。反过来，只让前两步错，第 3 步开始的输出全部恢复。

SSD 的一项关键简化是所有状态方向共享一次衰减。若更新前还要沿本行键的方向读旧值，再根据误差写入，独立的 $J$ 就不再这样容易准备。下一章从[这个方向上的修正](./correction.md)出发，重新安排块内计算。
