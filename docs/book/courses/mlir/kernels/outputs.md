---
title: 借用输出缓冲区与返回第二个结果
description: 比较写入目的地、临时借用和外部可见的权重，区分消除复制、消除分配与转移空间责任。
keywords: Softmax、目标缓冲区、外部使用、别名、原地更新、空张量消除、Pass 顺序、eliminate-empty-tensors
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

# 借用输出缓冲区与返回第二个结果

行内暂存和重算看起来形成一笔交易。想省下 $N$ 个数的空间，就得多算一遍指数。如果调用者已经准备好一个能写也能读的概率数组，计算期间还没有人来读它，这笔交易就多了一个选择。

## 消掉复制以后，指数存在哪里

先从上一节的整表程序出发。在 One-Shot Bufferize 前加入 `--eliminate-empty-tensors`。把[原结果](../../../../../examples/mlir/kernels/results/buffers.mlir)和[变换后的结果](../../../../../examples/mlir/kernels/results/destination.mlir)各自最后一段 `linalg.generic` 并排看。

| 观察点 | 原结果 | 分解后消除空张量 |
| --- | --- | --- |
| 除法读哪两块 | `%alloc` 和 `%alloc_2` | 同左 |
| 除法写到哪里 | `%alloc` | 调用者的 `%arg1` |
| 最后还要复制吗 | `%alloc` 复制到 `%arg1` | 不用 |
| 全尺寸临时分配 | 一块 | 一块 |

第二份程序把**除法的写入**直接送到最终位置。向上回查，指数计算的输出仍是 `%alloc`。因此只在最后找不到 `copy`，还不能判断权重用了多少工作空间。但两条管线用的是同一份输入，调用者的目的地从一开始就在函数签名里。为什么指数没有用上它？

## 空张量消除与 Softmax 分解的先后次序

沿[分解后的 IR](../../../../../examples/mlir/kernels/results/expanded.mlir)反向走。从 `materialize_in_destination` 要交付的 `%8` 回到除法，找到它的 `outs(%1)`。`%1` 来自 `tensor.empty`。指数也有一个 `outs(%1)`，但那是另一个使用点。[这版消除算法](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/EmptyTensorElimination.cpp#L123-L179)沿可共享缓冲区的等价关系回查，替换找到的那个操作数。把除法的目的地换掉，不会顺带改写指数的目的地。

现在调换次序。先看[分解之前的结果](../../../../../examples/mlir/kernels/results/early-tensor.mlir)。`tensor.empty` 还在文本中，却已失去使用者。`linalg.softmax` 的 `outs` 改为从 `%arg1` 得到的可写张量。接着[分解方法](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L2886-L2914)把这同一个目的地传给指数和除法。到[缓冲化之后](../../../../../examples/mlir/kernels/results/early.mlir)，两者都写 `%arg1`，求和也从那里读，整张临时表消失了。

[三行五列的实调](../../../../../examples/mlir/kernels/results/contrast.txt)核对了所有概率。原版和分解后才做消除的版本都申请了两次，分别为 124 和 76 字节。提前做消除后只申请 76 字节。下一节会核算这些字节。此处重要的是，**分解前一次选择能同时影响分解后的两个使用点**。晚一步做相同的变换，能沿着同一条关系回查到的范围就变了。

## 第一次写 P 的内容可以是 E

换一个问题。既然调用者在函数返回前不读 $P$，能否直接用它保存第一次算出的权重？[`borrow`](../../../../../examples/mlir/kernels/rows.mlir)的核心是两次调用。省略类型后，传入的位置尤其清楚。

```mlir
%s = func.call @save(%x, %i, %p, %i) ...
func.call @normalize(%p, %i, %s, %p, %i) ...
```

第一次调用结束，第 $i$ 行装着 $E$，分母已经确定。第二次调用的输入和输出有意相同。归一化第 $j$ 格前，这一格仍保存 $E_{ij}$。执行该次除法以后，只有更靠后的列还要读自己的指数。用这个不变量逐列推进，最后全行都变成 $P$。若输出只能写、每次写都会触发外部消费，或外部还要读未归一化的权重，就不能直接使用这份论证。

提前消除空张量的版本仍按整表分阶段计算，需要一个长度为 $R$ 的行向量。`borrow` 还改变了行间次序，只保留当前行的标量，因此不再单独申请工作数组。每个指数只算一次，对 $P$ 仍有两轮写和一轮读。“没有临时数组”和“只向输出写一次”是两项独立的性质。

## 第二个结果把最后一次读取移到了函数外

现在诊断工具还要取走平移后的指数 $E$。例如一行输入完全相同，$E$ 每格都是 1，$P$ 每格都是 $1/N$。让工具读已经被覆盖的数组会立刻暴露错误。

[`both`](../../../../../examples/mlir/kernels/rows.mlir)接收两个独立的结果区。`save` 直接填充 $E$，`normalize` 从 $E$ 读，向 $P$ 写。交付以后，调用者允许修改 $P$ 再检查 $E$。即使某行只有一格，两个值恰好都是 1，这项权限也要求把它们分开。

| 三行五列 | 调用者的结果空间 | 内部数组申请 |
| --- | ---: | ---: |
| `scratch` | 60 字节 | 20 字节 |
| `borrow` | 60 字节 | 无 |
| `both` | 120 字节 | 无 |

只数 `malloc` 会把后两项放在一起。只数总字节又容易把接口扩展当成优化退步。**比较实现之前，先固定调用者究竟要拿走什么。** 如果允许把权重按行交给回调、接收后即丢弃，那么要重新分析的是回调结束时谁还可以读那行，不能直接沿用整表返回的结论。
