---
title: 输入布局与目标特性怎样改变指令选择
description: 把同一行 B 放到四个不相邻的位置，再固定 LLVM IR，单独开启 AVX 和 FMA。
keywords: 转置布局、跨步访存、AVX、FMA、指令选择、浮点收缩
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

<script setup>
import RightAddress from './RightAddress.vue'
</script>

# 输入布局与目标特性怎样改变指令选择

上一节有一条很经济的读取，`movups (%rbx), %xmm2` 一次取得了 $B$ 的四个数。把 $B$ 的逻辑形状、参与乘法的项和计算顺序都固定住，只改变数据在内存里的排列，这条读取就可能消失。

## 四个数在内存中是否相邻

在 `pair` 中，$B$ 按行连续存放。相对于第一个元素，$B_{kj}$ 的元素偏移是 $4k+j$。另一位调用者已经有了按行存放的 $B^\mathsf T$。要取同一逻辑元素，应该读 $B^\mathsf T_{jk}$，元素偏移变成 $jK+k$。固定 $k$，相邻两列在内存中相隔 $K$ 个位置。

<RightAddress />

例如 $K=5,k=2$，在转置版里从偏移 2 连读四个数，前三个来自第 0 列，第四个已经跨到第 1 列开头。即使读的四个地址全在分配范围内，得到的操作数还是错了。

[`columns`](../../../../../examples/mlir/kernels/panel.mlir)使用 `memref<4x?xf32>`，显式取四个标量，再用 `vector.from_elements` 排回列号顺序。这样两次 `step` 甚至不需要知道数据曾经转置过。[`_mlir_ciface_columns` 的循环](../../../../../examples/mlir/kernels/results/panel.txt)用四条 `movss` 取数，两条 `unpcklps` 各拼出一对，最后 `movlhps` 组成一个四分量向量。随后这个向量放在 `%xmm4`，仍然供两个乘法共享。

四个元素、一次使用还是两次使用、多少条加载指令、触及多少条缓存线，这几件事要各自计算。若为了得到按行的 $B$ 先复制一遍，还应计入整理数据的成本。[本实验](../../../../../examples/mlir/kernels/execute.py)在进入函数前准备两种布局，比较的是给定布局后的代码。

## 固定布局，给同一份 IR 增加目标特性

回到 `pair`。现在固定[优化完的 LLVM IR](../../../../../examples/mlir/kernels/results/panel.ll)，只在 `llc` 的目标选项中增加 `-mattr=+avx,+fma`。读[第二版汇编](../../../../../examples/mlir/kernels/results/avx.txt)时先找输入的四个相邻元素，再找哪个寄存器装着 $C$ 的第一行。机器换了寄存器编号。

| 要完成的事 | 基础 x86-64 | 加入目标特性 |
| --- | --- | --- |
| 从 $A$ 取一个数并广播 | `movss` 再 `shufps` | `vbroadcastss` |
| 更新第一行 | `mulps` 再 `addps` | `vmulps` 再 `vaddps` |
| 第一行写回源 | `%xmm0` | `%xmm1` |

这里依然是四列。目标允许更宽的指令，眼前这个更新的向量类型却仍然是 `<4 x float>`。同样，有 FMA 能力也不能直接把这对乘加合成一次舍入。[`fmul` 和 `fadd`](../../../../../examples/mlir/kernels/results/panel.ll)没有授予这种收缩的 `contract` 许可。可对读 [LLVM 的浮点标志](https://llvm.org/docs/LangRef.html#fast-math-flags)和[上一组向量实验](../vectors/rounding.md)。

## 只靠一次乘加就能区分舍入约定

令 $K=1$，左上角初值为 $-1$，两个因子为 $1+2^{-13}$ 和 $1-2^{-13}$。它们都能用 `f32` 精确表示。精确乘积为 $1-2^{-26}$。在 1 下方，相邻的单精度数是 $1-2^{-24}$，所以先乘再舍入会得到 1。再加初值，结果为零。若直到加完才舍入，就得到可以精确表示的 $-2^{-26}$。

[`round` 四行记录](../../../../../examples/mlir/kernels/results/calls.txt)在左上角都给出零，来自基础目标的四次实际调用。增加 AVX 与 FMA 的版本只做离线代码生成。这个对照解释了为什么在换目标时还应回到源程序的数值约定，单看乘加指令的条数无法判断结果是否符合要求。
