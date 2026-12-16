---
order: 30
title: MLIR 编译器构造
updated: 2026-12-15
prev: false
next:
  text: MLIR 专题补读目录
  link: /notes/compile/mlir/chapter_plan
---

# MLIR 编译器构造

编译器把程序存成什么样，决定了它能方便地看见哪些关系。读到一条矩阵乘法，可以认出求和的方向。把它展开成循环，就能看清每次读哪两个数。继续写成一连串地址运算和跳转，离机器近了，想认回原来的矩阵乘法却难了。

MLIR 提供了一套同时容纳多种表示、在它们之间转换的基础设施。在这门课里，你会看到编译器如何定义一种操作，如何让一个不知道它名字的通用变换利用它提供的信息，又怎样把它变成可以执行的程序。

**按章读请从[教材目录](../../../book/courses/mlir/index.md)进入。** 第一章[同一段程序的几种表示](../../../book/courses/mlir/representation/representations.md)从一块矩阵讲起。一次矩阵乘法怎样逐步展开，一条条件语句又怎样保留在程序里？从这两个例子出发，前八章会带你在 C++ 中构造函数，最后让[生成器](../../../book/courses/mlir/representation/from-tree.md)自己从树上读出分支和循环。还可以从[专题补读目录](./chapter_plan.md)继续，逐步读到变换、方言定义、张量、内存和机器代码。也可以用[学习起点与自查](./learning_path.md)选择中途进入的位置。

如果刚读完[普通 CFG 的生成](../../../book/courses/traditional-compiler/control-flow/from-tree.md)和[沿路径读懂 SSA](../../../book/courses/traditional-compiler/control-flow/ssa.md)，可以带着 `choose` 进来。在[构造加法](../../../book/courses/mlir/representation/building-ir.md)时，原值和加法结果都能用。到了[有分支的函数](../../../book/courses/mlir/representation/values-ssa.md)，同一条返回指令该用哪个值？用[一个有结果的选择](../../../book/courses/mlir/representation/region-results.md)写出同一段程序，再沿[循环的回边](../../../book/courses/mlir/representation/loop-carried-values.md)走一圈。想知道一路用过的操作在内存中怎样相连，可以直接看[同一份程序里的三种关系](../../../book/courses/mlir/representation/symbols.md#同一份程序里的三种关系)。

## 在程序里找一个值

例如[归约中的求和循环](../ai-basics/reduction.md#一个只能加一次的初值)。一次也不进入循环体，结果是什么？用 [`scf.for`](../../../book/courses/mlir/representation/loop-carried-values.md) 读，先找到初值。换成[控制流方言](./dialects/cf.md)，就要沿着通往条件块的边，看这一次到底传入了什么值。再回到[传统编译器](../../../book/courses/traditional-compiler/control-flow/loop-ssa.md)，同一个问题会出现在基本块和 SSA 的讨论里。

## 分类与职责

侧栏按机制查阅。按章连读请从[课程目录](../../../book/courses/mlir/index.md)开始。

| 想解决的问题 | 入口 |
| --- | --- |
| 看懂操作、值、区域、类型与作用域 | [核心概念](./core/index.md)、[方言语义](./dialects/index.md) |
| 增加一种计算或改变程序 | [编译器机制](./compiler/index.md)、[变换](./compiler/transforms/index.md)、[操作定义](./compiler/ir_definition/index.md)、[转换](./compiler/conversion/index.md) |
| 判断变换什么时候合法 | [分析](./compiler/analysis/index.md)、[优化](./compiler/optimization/index.md) |
| 将张量落实为实际读写 | [Tensor](./dialects/tensor/index.md)、[Linalg](./dialects/linalg/index.md)、[MemRef](./dialects/memref/index.md)、[缓冲化](./compiler/memory/index.md) |
| 生成调用与目标代码 | [LLVM](./dialects/llvm/index.md)、[CPU lowering](./compiler/lowering/index.md)、[GPU](./dialects/gpu/index.md)、[目标后端](./compiler/targets/index.md) |
| 阅读一个完整算法或编译系统 | [贯通教程](./tutorials/index.md)、[算法](./tutorials/kernels/index.md)、[实际编译链](./tutorials/pipelines/index.md) |
| 查询版本、工具、接口与领域表示 | [使用指南](./guides/index.md)、[方言扩展](./dialects/extensions/index.md)、[主题索引](./coverage.md) |

## 版本与验证

基础版本为 LLVM [llvmorg-20.1.8](https://github.com/llvm/llvm-project/tree/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/mlir)。遇到[在线文档](https://mlir.llvm.org/docs/)与实验语法有差别时，先核对所用版本。完整输入、只解释一段机制的代码片段和预期失败的反例要分开读。哪些检查可以发现哪种错误，见[阅读与验证 IR](./guides/inspecting_ir.md)。

[返回编译器总目录](../index.md)
