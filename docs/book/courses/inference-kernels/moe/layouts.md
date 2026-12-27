---
description: 为同一个带空组的专家批构造逐行编号、对齐结束位置和定长掩码布局，逐项计算激活、权重和尺度地址。
keywords: DeepGEMM、MGroupedContiguous、psum、MGroupedMasked、SFA、SFB
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import Layouts from './Layouts.vue'
</script>

# DeepGEMM 的三种专家布局与尺度地址

以下几节使用 DeepGEMM 提交 `09e7d8e7`。库里有多种架构和量化路径，这里选择 SM90 的 FP8 1D2D 实现。名称中的 1D 指激活按行划分归约组，2D 指权重按二维块共享尺度。只沿前向的 $M$ 维分组，所有专家的 $N,K$ 相同。

设四位专家收到的行数为 $(129,0,2,70)$，$N=384,K=256$，组起点按 128 行对齐。追踪一个输出元素，**专家 2 的局部行 1、输出列 128**。以下行列均从零开始。

## 连续布局的两种描述

[连续入口](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/gemm.hpp#L184-L253)接收二维激活和三维权重。所有专家共享一条物理行轴。专家 0 占用 $[0,129)$，下一组要从 256 开始。专家 1 为空，专家 2 仍从 256 开始，专家 3 则从 384 开始。

逐行编号布局给每一行一个整数。有效行存专家号，空隙用负值标记。块首的整数告诉内核应当取哪一份权重。表长等于激活的物理行数。它与[第 31 章的分派编号](./scatter.md)含义不同，同一专家的每一行会存下相同的编号，单靠它找不回原来的词元。

另一种布局只存四个结束位置 `[129,256,258,454]`。源码称为 psum。设有效区间为 $[b_e,d_e)$，有

$$
b_0=0,\qquad d_e=b_e+m_e,\qquad
b_{e+1}=\mathrm{alignUp}(d_e,128).
$$

空专家 1 的终点是 256。若误将未对齐的逻辑前缀和 `[129,129,131,201]` 传入，第二组的结束位置会落在对齐起点之前。错误很隐蔽，元数据长度完全正确，任务却少了一半。

以专家 1 为例。[调度器](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/gemm.cuh#L208-L225)按 32 位无符号数计算 `129 - 256`，回绕成 4294967169。接着[向上取整除法](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/math.cuh#L21-L33)先加 127 再除以 128，加法又回绕成了 0。再往后两个结束位置 131、201 也小于对齐起点 256，同样得到零块。正确的行块数是 `[2,0,1,1]`，误传后只剩 `[2,0,0,0]`。

[主机复算记录](../../../../../examples/inference-kernels/moe/results/upstream.txt)末尾的 `bad` 只复现这段整数运算，不向设备传递错误布局。三列块的情况下，专家 2、3 的六个任务消失了。构造元数据时可对照[上游输入构造](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/generators.py#L378-L438)核验区间。

## 掩码布局把每位专家放在固定的基址

[掩码入口](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/gemm.hpp#L272-L320)接收 $[E,C,K]$ 激活和 $[E,C,N]$ 输出，`masked_m[e]` 是这一批真正有效的行数。若容量 $C=256$，专家 2 从物理行 512 开始，局部行 1 就是 513。固定容量允许提前准备缓冲区，在设备上改变每组有效行数。调用者仍须确保 $0\le m_e\le C$，且有效行排在组首。

还要留意写回的粒度。这里的[输出描述符](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/runtime_utils.hpp#L367-L381)把专家区展平为 $EC$ 行，最后一块可能按整个行块写回。一个简单的充分条件是对每位专家都保证 $B_M\lceil m_e/B_M\rceil\le C$。本例容量 256 是候选块高 64、128 的公倍数。若改成 130，某专家有 129 行，块高 128 时第二块可能写到下一位专家的区域。仅凭有效行数小于 130 不能保证安全。

<Layouts />

连续布局共用 512 行存储，掩码布局预留 1024 行。两者有效行都是 201。掩码长度四个整数，psum 也是四个整数，错误接入时形状检查有可能完全通过。

## 一个输出元素要找四个输入地址

取上述输出的第二个归约组，组号 $g=1$，归约起点 $h=128$。先看按行连续的两个操作数。用展平后的行号 $p$ 访问激活，权重按 $[E,N,K]$ 存放，NT 乘法的右操作数在数学上转置。

$$
\mathrm{off}_X=pK+h,\qquad
\mathrm{off}_W=(eN+n)K+h.
$$

每个 FP8 元素一字节。切换布局，$p$ 从 257 变为 513，权重行 $eN+n=896$ 保持不变。下面计算尺度偏移，单位改为 FP32 元素。

激活尺度 SFA 在内核使用的布局中让**相邻行的尺度连续**。记相邻归约组的步长为 $L_A$，连续布局的偏移为 $gL_A+p$。若每组间距恰为 512，目标偏移是 769。掩码布局相当于为每位专家另开一张尺度表，每位专家有 $G_K=K/128=2$ 列尺度，偏移为 $(eG_K+g)L_A+i$。本例 $L_A=256$，局部行 $i=1$，得到 1281。

权重尺度 SFB 每位专家只需 $G_NG_K=3\times2$ 个数。若组内按归约组连续存放，偏移为 $eG_NG_K+\lfloor n/128\rfloor G_K+g=15$。若按输出列组连续存放，则为 $eG_NG_K+gG_N+\lfloor n/128\rfloor=16$。同一逻辑尺度对应的物理偏移变了。

以上用的是内核实际收到的步长。沿 [SM90 的尺度分支](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/layout.hpp#L34-L43)到[激活尺度转换](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/smxx_layout.hpp#L55-L77)，相邻行的元素步长须为 1，列步长等于把行数向上对齐到 16 字节后的紧凑长度，即 FP32 下的 $L_A=\mathrm{alignUp}(M,4)$，掩码布局把 $M$ 换成 $C$。不满足直接复用条件的输入会先转置或复制。[权重尺度检查](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/utils/layout.hpp#L133-L140)则允许上述两种连续方向。读到一个 `float*` 时，至少要弄清连续方向、专家间距、偏移单位，才能把代码还原为上一节的两个乘数。

下一步让设备自己得到专家号和行号。在那之前，主机还要决定[一块究竟处理多少行](./config.md)。
