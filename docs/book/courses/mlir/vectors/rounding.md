---
title: 浮点归约的次序与乘加的舍入次数
description: 分别改变加法的结合方式和一次乘加的舍入位置，用可精确构造的输入区分两种变化。
keywords: vector.reduction、reassoc、fastmath、重结合、FMA、math.fma、浮点误差、NaN
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Round from './Round.vue'
</script>

# 浮点归约的次序与乘加的舍入次数

上一节的一维归约把四项乘积合入一个初值。若把数据类型改成 f32，可以先把四项两两相加吗？若采用外积，每次更新一个部分和，可以让乘法与加法共用一条融合乘加指令吗？

这两个决定都可能影响结果，却各自改变了不同的舍入位置。[实验](../../../../../examples/mlir/tensor-compiler/vectors/inputs/round.mlir)把它们分开。以下都采用二进制单精度，舍到最近，正好居中时取尾数最低位为偶的一边。

## 保留每一项，移动加法的括号

从正零开始，按顺序相加

$$
(2^{24},\ 1,\ -2^{24},\ 3).
$$

在 $2^{24}$ 处，紧邻它的下一个更大的 f32 数已经是 $2^{24}+2$。第二项加完恰好居中，舍入后仍是 $2^{24}$。第三项把它抵消，最后得到 3。

其实只要移动括号，保持四项的先后次序，结果就可能改变。先算中间两项 $1-2^{24}=-16\,777\,215$，这个整数可以精确表示。于是 $\bigl(2^{24}+(1-2^{24})\bigr)+3$ 得到 4。

实验中的另一种写法还改变了配对次序。把第 0、2 项相加，第 1、3 项相加，再合并 0 和 4，结果也是 4。

[生成的归约](../../../../../examples/mlir/tensor-compiler/vectors/results/round.ll)使用 `llvm.vector.reduce.fadd`，显式带初值。本例没有授予重结合权限，[该操作的约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/llvm/docs/LangRef.rst#L19363-L19412)要求从初值起按元素次序相加。允许 `reassoc` 会把其他结合方式纳入可选实现，仍然不能由此预测目标会选择哪一棵归约树。

<Round />

## 保留累加次序，改变乘法之后是否舍入

现在只有一项乘积和一个旧值。令 $\delta=2^{-13}$，取

$$
(1+\delta)(1-\delta)+(-1).
$$

两个因子都能精确表示。精确乘积是 $1-2^{-26}$，而 1 的前一个 f32 数是 $1-2^{-24}$。若单独存下乘积，就会舍入到 1。再加上 −1，结果为零。若整个表达式只在末尾舍入一次，就能保留精确的 $-2^{-26}$。

源程序分别写了 `arith.mulf` 后接 `arith.addf`，以及明确要求融合语义的 `math.fma`。[实际结果](../../../../../examples/mlir/tensor-compiler/vectors/results/round.txt)与上面两步计算一致。后者翻成 [`llvm.fma`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/llvm/docs/LangRef.rst#L16528-L16567)，在本次固定目标的[汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/round.s)里却跳到了 `fmaf@PLT`。库调用同样可以提供一次舍入的语义。反过来，机器有 FMA 指令，也不自动赋予编译器合并两次舍入的权限。

## 无效贡献可以统一填零吗

若只给一个因子的无效位置填零，另一个因子仍可能是无穷，乘积会成为 NaN。即使两个因子都补了正零，多加一次正零也可能把原先应直接保留的负零变成正零。只要后续还观察符号位，差异就存在。

因此从整数方案迁到浮点，要分别核对可参与的项、合并顺序和每一步的舍入。仅在最后一次写回屏蔽无效输出，对这些已经进入有效输出的变化无能为力。
