---
title: 怎样区分显式向量化与 LLVM 自动向量化
description: 用同一段计算构造四条路径，固定中端与后端条件，沿 C 调用入口取证。
keywords: 向量化归因、LLVM Loop Vectorizer、SLP、opt、llc、性能对照、向量化、自动向量化
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 怎样区分显式向量化与 LLVM 自动向量化

[第一段汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/auto.s)和[第二段汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/masked.s)里都有两条紧挨着的 `addps`。每条指令同时处理四个 f32。只把算术部分截出来，几乎分不清哪一段来自显式向量化。

把目光往上移到访存。第一段连着取了两组数据。第二段却在检查一个字节的不同位，有时只取一个数。它们执行的都是第 51 章的

$$
y_i=2(x_i+1),\qquad 0\le i<N.
$$

这次需要解释两个现象。四个数从哪一步开始成组计算？同样是四个数，为什么取数和存数会相差这么远？

## 先保留完全相同的一份标量输入

[源程序](../../../../../examples/mlir/tensor-compiler/vectors/inputs/map.mlir)只写了一个 `linalg.generic`。输入和输出等长、不重叠，起始偏移为零，步长为 1。我们先将它变成[标量循环](../../../../../examples/mlir/tensor-compiler/vectors/results/loop.mlir)，经过 LLVM 方言翻译成[这份 LLVM IR](../../../../../examples/mlir/tensor-compiler/vectors/results/scalar-in.ll)。循环每次只读、算、写一个浮点数。**把这里的文件留住**，让同一份程序进入两次优化。

LLVM 有两种容易混在一起的[向量化机制](https://llvm.org/docs/Vectorizers.html)。Loop Vectorizer 能将循环的多次迭代合在一起。SLP 则能从已有的独立标量运算中找出可以成组执行的操作。为定位前一种机制，这组实验一直关闭 SLP。第一份还关闭循环向量化，第二份只打开这个开关。

在[工程的 `lines` 函数](../../../../../examples/mlir/tensor-compiler/vectors/check.py)中，前两次翻译结果会先逐字比较。随后运行的核心命令如下，`enable` 依次取 `false` 和 `true`。

```sh
opt -S -passes='default<O3>' -mtriple=x86_64-pc-linux-gnu -mcpu=x86-64 \
  -vectorize-slp=false -vectorize-loops="$enable" \
  -pass-remarks=loop-vectorize -o - < results/scalar-in.ll
```

优化后，[scalar](../../../../../examples/mlir/tensor-compiler/vectors/results/scalar.ll) 的计算还是单个 `float`，[auto](../../../../../examples/mlir/tensor-compiler/vectors/results/auto.ll) 中已经有 `<4 x float>` 的读、加、乘、写。这里还没有调用 `llc` 选择机器指令。再结合[循环向量化报告](../../../../../examples/mlir/tensor-compiler/vectors/results/remarks.txt)，可以把这次变化定位到 LLVM 中端。

## 再加入两种已经做过向量化的程序

| 版本 | 交给 LLVM 之前的决定 | 循环向量化 |
|---|---|---|
| scalar | 每轮一项 | 关 |
| auto | 每轮一项 | 开 |
| masked | [分块后显式向量化](../../../../../examples/mlir/tensor-compiler/vectors/schedules/line.mlir)，每块至多四项 | 开 |
| split | [手写主循环](../../../../../examples/mlir/tensor-compiler/vectors/inputs/split.mlir)每轮四项，余块逐项 | 开 |

后两份在进入 `opt` 之前已有四路运算。继续开着循环向量化，才能观察 LLVM 怎样处理剩下的循环。比较 auto 与 masked 时，改变的已经包括输入 IR 的结构、尾部处理和向量化发生的阶段。不能把时间差全记在一个开关上。

## 最终要找的是调用者进入的那段代码

四份优化结果都用 LLVM 20.1.8 的 `llc -O3`，固定 `x86_64-pc-linux-gnu`、`-mcpu=x86-64` 和位置无关代码。得到的汇编各自装成动态库。[同一段 C](../../../../../examples/mlir/tensor-compiler/vectors/line.c) 从各库查找 `_mlir_ciface_elementwise`，传入两个第 44 章见过的描述符。

文件中还有一个叫 `elementwise` 的函数。最初包装函数拆开描述符再调用它，优化后，循环体已进入包装函数本身。现在看一个加载或者一条分支，都先在文件里定位 `_mlir_ciface_elementwise`。这个习惯能避免把同一段计算的两份机器代码都算进一次调用。
