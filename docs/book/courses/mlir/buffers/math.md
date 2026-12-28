---
title: 浮点表达式的求值顺序、内建函数与数学库
description: 区分改变求和次序和为单个数学函数选择实现，追踪 exp 与 erf 在 LLVM IR 中留下的不同依赖。
keywords: 浮点数、结合律、fastmath、math.exp、math.erf、libm、intrinsic
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 浮点表达式的求值顺序、内建函数与数学库

## 换成浮点后，前缀公式要改写

上一节的整数错误发生在中间步骤。浮点数即使不溢出，交换两次加法的次序也会改变最终可观察的值。取二进制单精度、最近偶数舍入，初值为 $2^{24}$，两项贡献依次为 1 和 $-2^{24}$。

在 $2^{24}$ 处，向上相邻的可表示数相距 2。先加 1 恰好在中间，舍回 $2^{24}$，再加负项得到 0。先把初值与负项抵消，再加 1 却得到 1。这里三个输入都能精确表示。

如果接口承诺固定顺序、乘法与加法各舍入一次，[第 42.1 节的归约前缀](./loops.md)应写为递推

$$
p_0=D[i,j],\qquad
p_{k+1}=\operatorname{round}\big(p_k+
\operatorname{round}(A[i,k] B[k,j])\big).
$$

把循环部分和从内存移到同精度标量，可以保持这个递推。改成树形归约会改变括号。收缩成融合乘加会省去一次舍入。必须分别核对源操作与允许的浮点变换，如允许重结合的 `reassoc` 和允许收缩的 `contract`。本专题没有给任意浮点矩阵计算附加这类许可。贯穿基线仍使用 `i32`。

## 一个标量操作到了 LLVM 会剩下什么

再往前一步。假如每格写回前还要计算一个数学函数，循环已经告诉我们对哪些元素调用它。把函数名交给后端时，仍要决定由谁提供实现。为单独观察这个选择，[`math.mlir`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/math.mlir)放了两个 `f64` 函数。先运行 `convert-math-to-llvm`，再用 `convert-math-to-libm` 接手余下可用数学库表示的操作。在这版[翻译结果](../../../../../examples/mlir/tensor-compiler/buffers/results/math.ll)中，有两种相似的调用。

```llvm
%2 = call double @llvm.exp.f64(double %0)
; 另一个函数
%2 = call double @erf(double %0)
```

`llvm.exp.f64` 是 LLVM 认识的内建函数，表明要计算双精度指数。后端仍要为目标选择实现，不能据此断言机器有一条精确的指数指令。`erf` 在模块中只有普通的外部声明。在本机链接时由数学库提供误差函数的实现。两者都能通过 IR 检查，只有到生成和链接目标代码时，才知道还需要解析哪些符号。

[宿主对照](../../../../../examples/mlir/tensor-compiler/buffers/native.py)用 −1、0、0.25、2 四个输入，和 Python 数学函数比较，相对容差 $10^{-13}$，绝对容差 $10^{-15}$。这足以发现一些接错函数或传错宽度的错误。两侧可能用了同一套数学库，四个值相近也没有给出对所有输入的舍入误差界。
