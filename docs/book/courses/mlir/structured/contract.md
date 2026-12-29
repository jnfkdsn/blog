---
title: 带初值和偏置的矩阵乘法该返回什么
description: 从两种调用者划定同一项张量操作的输入、输出和形状前提，确定结构化程序的入口。
keywords: 自定义张量操作、算子分解、matmul_bias、目的操作数、返回中间值、结构化计算、可观察结果
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import Routes from './Routes.vue'
</script>

# 带初值和偏置的矩阵乘法该返回什么

第 1 章算完矩阵乘加就将每一项乘 2。现在把最后一步改成加一个向量，向量中每个数负责一列。一位调用者只想取最后的矩阵。另一位在调试模型，还想看加偏置之前的结果。增加这个返回值，矩阵乘加需要再算一遍吗？

先把程序的定义写全。A 为 $M\times K$，B 为 $K\times N$，初值 D 为 $M\times N$，列偏置为长度 N 的向量 $b$。在本章的小整数输入域内，所有乘积与中间和都能用有符号 `i32` 表示。对任意输出位置，

$$
C[i,j]=D[i,j]+\sum_{k=0}^{K-1}A[i,k]B[k,j],\qquad
Z[i,j]=C[i,j]+b[j].
$$

两个调用者名为 `@last` 和 `@both`。`@last` 返回 Z，`@both` 依次返回 C 和 Z。四个输入都必须保持原值。在本章的宿主实验里，选择 `@both` 的调用者取得两份可写结果，返回之后改 Z 也不能改动 C。所有轴都允许长度为 0。若输入尺寸不相容，拒绝本次计算。偏置为一维，除非 $N=1$，否则长度 1 也不能代替 N 项。

## 从同一个定义保留两个结果

[源程序](../../../../../examples/mlir/tensor-compiler/structured/inputs/contract.mlir)里有两份函数。它们都使用下面的自定义操作，`@last` 只在 `return` 上省去 `%c`。

```mlir
%c, %z = "lesson.matmul_bias"(%a, %b, %init, %bias)
    : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
   -> (tensor<?x?xi32>, tensor<?x?xi32>)
return %c, %z : tensor<?x?xi32>, tensor<?x?xi32>
```

这里两个结果是两个可以分别使用的 SSA 值。源操作一次就定义了它们。仅据结果的数目，既不能断定会进行两次矩阵乘法，也不能断定会分配两个中间数组。

<Routes />

切换返回方式，注意分解后 C 一直有一条边通向偏置加法。选择 `@both` 时才多出直接通向函数返回的那条边。**中间值参与计算**和**调用者有权取回这个值**是两个条件。只要区分清楚，后面就能判断把偏置挪到别处会破坏哪一项要求。

## 为什么要保留一份结构化程序

[`Lesson.td`](../../../../../examples/mlir/tensor-compiler/structured/Lesson.td)让前端能直接说出这项组合计算，方便给它附加完整的形状约束。要复用已有的矩阵乘法、切片和分块工具，可以把它分解成 `linalg.matmul` 和一条按列加偏置的 `linalg.generic`。前者的结果取名 C，后者的结果取名 Z。

这样选择有一个实际代价。若原来有专门处理整项计算的库入口，过早分解后要再识别两条操作的关系。还得检查库是否支持非零初值，能否同时提供两份结果。即使库把加偏置合并到了最后一次写出，只交出 Z 的接口也不能单独实现 `@both`。因此这里先给专用操作定清语义，再选择通用的分解，保留一份可与其他实现对照的起点。

## 从哪里开始运行

下载[实验包](../../../../../examples/labs/index.md#mlir)，进入 `examples/mlir/tensor-compiler/structured`。只用 Python 标准库执行 `python3 check.py`，可以先对着已有记录算第 1 行第 0 列。[手册](../../../../../examples/mlir/tensor-compiler/structured/README.md)列出构建条件。设好 `LLVM` 后可执行

```sh
python3 check.py --build --compare
runs/tensor-opt inputs/contract.mlir --split-bias
```

第二条打印的就是[共同输入 structured.mlir](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)。下一节看其中的四条检查，再看两条计算。当前的 CPU 对照已让这份程序实际执行。后续讲缓冲化时从它出发研究存储，讲调度时仍从它出发改变计算顺序，这样每种选择都能和同一份结果要求对上。

若是从第 6 章直接跳来，只需先掌握一个约定。引号里的名称由本课驱动注册，`--split-bias` 是我们自己写的变换。系统的 `mlir-opt` 负责接收分解完成后的标准方言。想查注册、操作定义与验证器的实现，可回读[方言专题](../dialect/clamp.md)。
