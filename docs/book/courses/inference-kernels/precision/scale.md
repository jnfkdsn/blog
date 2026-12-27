---
description: 比较二次幂、两级浮点和普通分组尺度，按同一份激活重算字节数与舍入误差。
keywords: MXFP8、MXFP4、NVFP4、UE8M0、microscaling、block scaling
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import BlockScale from './BlockScale.vue'
</script>

# MXFP4 与 NVFP4 怎样表示每一组的尺度

设一组数中最大的绝对值是 7。E2M1 的端点为 6。理想的反量化乘数 $7/6$ 可以把这个大数对准端点。如果乘数只能是 2 的整数次幂，为了不截断它，最小只能取 2。此时 7 除以 2 得 3.5，舍入到 4，还原成了 8。另一项 0.4 则落到了零上。两次舍入都符合 E2M1 的规则，误差的源头还包括选尺度时的限制。

## MX 的共享指数

[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=14)让 32 个元素共用一个八位指数。这里把尺度格式写作 UE8M0。字节 $b=0,\ldots,254$ 表示 $2^{b-127}$，255 留给 NaN。特别地，字节 0 对应 $2^{-127}$，不能把全零字节当成浮点零。

给定组峰值 $a>0$ 和元素格式端点 $F$，本实验采用[向上取整的尺度策略](https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize)，按下式生成指数和实际乘数。

$$
e=\lceil\log_2(a/F)\rceil,\qquad b=e+127,\qquad s=2^e.
$$

在指数可表示的条件下，$a/F\le s<2a/F$。这条不等式保证了范围，实际使用的刻度可能接近最紧尺度的两倍。MXFP8 在这里取 E4M3FN，$F=448$。MXFP4 取 E2M1，$F=6$。格式规定了哪些数可以保存，选哪个指数仍是编码算法的决定。

直接用 FP32 算 `ceil(log2(a/F))` 还有一个边界。取 $F=6$，$a$ 为 FP32 中紧接在 96 上方的数。数学上指数应为 5，浮点对数却可能舍入到恰好 4。[程序](../../../../../examples/inference-kernels/precision/blocks.py)用 `frexp` 拆出 $a=m\,2^r$，其中 $1/2\le m<1$。把 $6$ 也写成 $0.75\times2^3$。若 $m\le0.75$ 就取 $r-3$，否则再加一。对 448 同理，比较的尾数换成 0.875，指数换成 9。最后用所选指数对应的乘数检查它确实覆盖了峰值。

<BlockScale />

## NVFP4 的两级浮点缩放

另一种安排给每 16 个 E2M1 元素一个 E4M3FN 尺度，并给整张张量一个 FP32 乘数。这样组尺度能在相邻二次幂之间取值。记全张量峰值为 $A$，组峰值为 $a_g$。依照 [vLLM 的参考量化](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L77-L105)，用反量化方向写出三个步骤。

$$
h=\frac{A}{448\cdot6},\qquad
r_g=\operatorname{E4M3FN}\left(\frac{a_g}{6h}\right),\qquad
c_j=\operatorname{E2M1}\left(\frac{x_j}{h\,r_g}\right).
$$

读取时恢复为 $h\,r_g c_j$。源码传入的 `global_scale` 是 $1/h$。编码数据时要用**已经舍入的** $r_g$，否则编码者和读取者会使用不同的刻度。若 $h=1$，上一例的 $7/6$ 先舍入到 1.125，7 的归一化值略大于 6，饱和后还原成 6.75。更细的尺度没有消除截断。

实际程序还要约定全零张量、全零组和尺度下溢时的行为。例如全零组可以存全零数据码并指定单位尺度。若一组原本有非零值，组尺度却舍入成了零，选择让整组归零或把尺度提高到最小正值会得到不同结果。[实验程序](../../../../../examples/inference-kernels/precision/blocks.py)对这批输入检查峰值、指数范围和编码后的正尺度，拒绝把未覆盖的边界静默带入比较。

## 缩小尺度组未必增加存储量

一份 $32\times512$ 的激活有 16 384 个值。只计有效数据和尺度，暂时不做设备对齐。

| 数据与分组 | 数据字节 | 尺度字节 | 合计 |
|---|---:|---:|---:|
| E4M3FN，每 128 项一个 FP32 | 16 384 | $128\times4$ | 16 896 |
| MXFP8 | 16 384 | $512\times1$ | 16 896 |
| MXFP4 | 8 192 | $512\times1$ | 8 704 |
| NVFP4 | 8 192 | $1024\times1+4$ | 9 220 |

前两行尺度数量相差四倍，存储量相同。后两行元素码完全同型，尺度的范围、精度和数量都不同。要把它们送进矩阵乘法，还需要知道[每个部分和应该乘哪两个尺度，以及如何找到它们](./layout.md)。
