---
description: 跟随 FLA 的一次 Triton 调用，把五个内核和 U、W、块入口、残差及最终状态对应起来，检查变长序列。
keywords: Flash Linear Attention、FLA、Gated DeltaNet、Triton、分块前向、变长批次
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import Flow from './Flow.vue'
</script>

# FLA 分块前向的五个内核与三种状态

把 129 行交给 [Flash Linear Attention 的分块前向](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/gated_delta_rule/chunk_fwd.py#L19-L108)，取块长 64。两个整块和一个单行尾块，在做三角求解时可以各自开工。可一旦某个程序需要第 129 行的实际写入量，它就得知道前 128 行留下了什么。

下面按这次前向的执行顺序追踪。单请求、16 个头，键宽和值宽均为 128，$Q,K$ 预先归一化，读入已经算好的对数门和步长 $\beta$。未开启上下文并行。[trace.py](../../../../../examples/inference-kernels/scan/trace.py) 先预热，再用 Triton 的启动钩子收集[实际名称](../../../../../examples/inference-kernels/scan/results/trace.json)。程序另在 Triton 3.5.0 的启动函数处记录实际网格。钩子能回答哪些 Triton 内核被调用，不能分解各自耗时，也不记录所有框架操作。例如[分块入口分配末态时](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/common/chunk_delta_h.py#L678-L689)还会将它清零，16 条请求就要初始化 16 MiB。

<Flow />

## 前三次启动还不需要入口状态

第一次 `chunk_local_cumsum_scalar_kernel` 按块积累对数门并换底。第 129 行虽然是整条请求的最后一行，却是新块的第一行，它的前缀只含这一步。旧衰减已经进入前块传来的状态。

第二次 `…intra_sub_chunk` 计算[三角系统](./solve.md)的局部逆。对照[块内分派](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L461-L570)，实现里 `BT` 是整块长度，`BC=16`，每个程序处理两个相邻的 16 行子块。[求解公式](./solve.md)允许同时求两个对角子逆。实际的[指令安排](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L181-L217)先求 $B^{-1}$，立即算 $CB^{-1}$，再求 $F^{-1}$，得到 $-F^{-1}(CB^{-1})$。如此一来，形成交叉项时可缩短两个子逆同时占用寄存器的时间。

整块 64 行时，左右两半独立，每头每个时间块两个程序，共 $16\times3\times2=96$ 个。其中尾块右半的 16 个程序在检查起点后直接返回，只有 80 个进入计算。尾块左半也会跳过第二个 16 行子块，并用掩码保护首个子块的无效位置。

第三次 `…inter_solve` 用两个子逆和交叉项补全 64 行的解，并在同一次启动里算 $U,W$。[实现](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L277-L458)按左右半块分别乘右端，右上方恒为零的象限无需再乘。程序里 `Ai` 保存 FP32 子逆，`A` 按键的类型分配，表示求解后的矩阵。这里的 `A` 与上一章的连续衰减参数无关。单行尾块在这次启动里走[只计算上半部分的分支](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L327-L350)。本机编译的合并内核里同时可见 TF32 与 BF16 的矩阵乘加指令。FP32 子逆缓冲描述存储格式，不能据此判定乘法精度。

若改为 32 行块，第二次已能完成整个块的三角逆，第三次变为 `…kernel_wy`，专门生成 $U,W$。这一次有五个块，第二次的程序数反而是 $16\times5=80$。同为三次启动，工作的切法和中间数组已经改变。

## 第四次启动把时间依赖集中在一个循环里

[状态内核](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/common/chunk_delta_h.py#L180-L303) `…kernel_h_blockdim64` 将同一个值方向上的所有键分量放在一个程序里，按请求、值头和值列分片并行。名字里的 64 对应它沿键宽分片处理状态的方式。换时间块长 32，仍可以见到这个名字。

一次循环处理一块。设进入循环时寄存器里持有 $S$，核心顺序可写成

```python
h[j] = cast_for_output(S)            # 写入口，供第五个内核用
Z = u[j] - w[j] @ S
v_new[j] = cast_for_output(Z)
S = p_last * S + K[j].T @ (decay_to_last * Z)
```

实际实现对参与矩阵乘法的块另有类型转换。`v` 这个形参在此处收到的是 `u`，沿着调用点看才能分辨。状态循环把未乘末端衰减的 $Z$ 留给输出内核，再用衰减到末行的版本更新 $S$。否则，同一行残差在读出和传递时会算错其中一处。

末位置按 `min((i_t + 1) * BT, T) - 1` 计算。单行尾块真正的末行就是它自己。前两块的传播已经完成，此处只再应用一个门。最后单独写 `final_state`。

## 第五次启动按块恢复各行输出

[输出内核](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/common/chunk_o.py#L109-L162) `chunk_fwd_kernel_o` 能够再次铺开时间块。它读 `h[j]` 计算旧历史项，生成带衰减、含对角的 $QK^\top$，再与 `v_new[j]` 相乘。代码把公共查询缩放施加给两项。代码中的 `q` 在本次实验里已经归一化，但尚未乘 $1/\sqrt{d_k}$。这一点与推导里把缩放吸收进 $Q$ 的记法等价。

把所有位置和状态的关联列出来，最容易看出和上一章的差别。

| 缓冲 | 129 行、块长 64 时包含的状态 | 本次类型 |
|---|---|---|
| `initial_state` | $S_0$ | FP32 |
| `h` | $S_0,S_{64},S_{128}$，每块的入口 | BF16 |
| `final_state` | $S_{129}$ | FP32 |

`h` 的最后一项还没看过第 129 行。vLLM 的 SSD 例中返回的中间数组存的是出口。把两边都称为“每块状态”容易掩盖这个差别。

## 拼接请求后，独立验证各块的入口

把上一章的 65、31、129 行重新拼起来，`cu_seqlens=[0,65,96,225]`。本次 FLA 用[请求编号和请求内块号](https://github.com/fla-org/flash-linear-attention/blob/7927d2690c6280ebaec1fe1213c1343cae271b3b/fla/ops/utils/index.py)组织工作。取得的六对索引为

```text
(0,0) (0,1) | (1,0) | (2,0) (2,1) (2,2)
```

丙的三个入口在拼接行号 96、160、224 之前，和上一章按请求重新对齐的方案一致。最后一个入口要用于最后一行，不能当作丙的最终状态。状态内核根据每条请求的块偏移写到正确的位置。

[fla_device.py](../../../../../examples/inference-kernels/scan/fla_device.py) 用 `return_intermediate_states=True` 取得这六个入口。它逐请求从不同的非零初态做 FP64 更新，在每个入口停一次，另算所有输出和三个末态。三类数据的整体相对二范数差依次约 0.345%、0.384%、0.301%。只改变甲的初态，再次执行，乙和丙的输出与末态逐元素相等。接下来还要验证末态的用途，[用同一行新的输入做单步更新](./update.md)。
