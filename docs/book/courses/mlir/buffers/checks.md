---
title: 为后续调度保留一条可复核的执行基线
description: 从第 37 章的结构化程序重建双出口基线，说明每个中间产物能回答什么，哪些结论仍需另证。
keywords: 执行基线、张量编译流程、差分测试、IR、形状检查、回归测试、调度
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 为后续调度保留一条可复核的执行基线

第 37 章留下了[两个结构化函数](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)。现在可以从外部传入四份带布局的对象，在两个出口之间选择，取回可以写入并独立归还的结果。本章保留这条路径，是为了让后续变换有一份可以逐层对照的实现。

## 从结构化操作到宿主调用的观测位置 {#一份源程序的几个观察位置}

[驱动的 `baseline`](../../../../../examples/mlir/tensor-compiler/buffers/check.py)读入原来的 `@both` 与 `@last`，只在同一个模块里追加一个无参调用者。以下文件来自这条路径。第 39 章分离目的的版本、第 40 章的自定义操作以及第 41 章准许改写 D 的约定各自独立。

| 想重新判断的问题 | 从何处检查 |
|---|---|
| 空归约时谁提供初值，偏置加几次 | [结构化函数](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)的两个目的与索引映射 |
| 哪个操作数的写入不能就地进行 | [只分析的副本](../../../../../examples/mlir/tensor-compiler/buffers/results/analysis.mlir)中的原地选择和冲突 |
| 哪个旧版本要在更新前单独保存 | [缓冲化](../../../../../examples/mlir/tensor-compiler/buffers/results/buffers.mlir)后的分配、复制与最终返回 |
| 结果移交以后，哪个调用者负责清理 | [处理所有权](../../../../../examples/mlir/tensor-compiler/buffers/results/owned.mlir)后的 `probe` |
| 偏置是否被挪进归约，形状检查是否在数据访问之前 | [循环](../../../../../examples/mlir/tensor-compiler/buffers/results/loops.mlir)与[控制流](../../../../../examples/mlir/tensor-compiler/buffers/results/cfg.mlir) |
| 入口期望怎样的对象，步长是否参与寻址 | [LLVM 方言](../../../../../examples/mlir/tensor-compiler/buffers/results/llvm.mlir)与 [LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll) |
| 调用和归还是否履行了约定 | [JIT 与 C 程序](../../../../../examples/mlir/tensor-compiler/buffers/results/entry.txt)和[动态输入记录](../../../../../examples/mlir/tensor-compiler/buffers/results/calls.txt) |

第一份诊断副本只供阅读。实际缓冲化从同一输入重新运行。原始结构化函数也单独保留。以后要研究换序、分块或融合，可以从还看得见迭代域和映射的地方进入，无须从指针加法里把它们猜回来。

## 比较调度版本时需要固定哪些条件 {#用什么比较另一个实现}

取 M 属于 $\{0,1,2\}$，K 属于 $\{0,1,2,5\}$，N 属于 $\{0,1,3\}$。对 36 组形状，分别给 A、B、D、偏置选择紧凑或带间距布局，得到 $36\times 2^4=576$ 组调用场景。每组先取 C 和 Z，再单取 Z。期望值来自独立的整数求和，输入限定在 −5 到 5，所有中间量都能用有符号 32 位整数表示。

另有十个[拒绝用例](../../../../../examples/mlir/tensor-compiler/buffers/native.py)。每个入口分别遇到行数、归约长度、输出列数、偏置长度不合，以及把 D 改成空矩阵但 A 仍有行的情形。子进程要因断言终止并给出对应维度的诊断。仅见进程中止还不能证明拒绝足够早。沿两个函数的入口看，四次检查都在数据复制和元素读写之前。读取尺寸字段是检查本身的一部分。

这些比较依赖**合法的宿主视图**。四份输入互不重叠，使用有效分配、正确阶数和正步长。每份视图内部的不同坐标也各占不同位置，见[第 38 章的反例](./address.md#正步长也可能让两个元素占同一格)。宿主不能传一个谎报容量的指针，再指望比较三个维度就能保护访问。另一个实现可以省去一整块复制，也可以换一组循环。只要沿用这份调用约定，它就仍须在合法输入域内满足数值、失败条件、输入保护和返回对象的要求。

## 哪些结论还没有得到

这是一条正确性基线。576 组通过不能代替对任意尺寸的论证。指令更少、静态复制更少，也没有直接回答哪一版运行得更快。下一步若要改循环顺序，首先要知道两次访问何时相遇、原来谁在前、换序后这些先后关系是否仍被保留。这会把第 38 章的地址方程接到 Affine 的整数约束和依赖分析上。
