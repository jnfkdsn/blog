---
title: 逐元素内联、块内融合与外部结果
description: 比较合并标量区域与保留局部矩阵乘法，沿两个函数出口核对实际生成的工作。
keywords: Linalg fusion、elementwise fusion、DPS、生产者融合、重复计算、外部输出、matmul、分块融合
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Exits from './Exits.vue'
</script>

# 逐元素内联、块内融合与外部结果

两份变换都叫融合。一份变换以后，原来两次标量计算进入了同一个区域。另一份变换以后，矩阵乘法的个数反而增加了。分辨它们最直接的办法，是找出传给消费者的值现在由哪条操作产生、在哪层循环里产生。

## 直接把一个标量代入另一个表达式

[逐元素版本](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/compose.mlir)先取 $P_{ij}=X_{ij}+1$，再取 $Z_{ij}=P_{ij}P_{ij}$。生产和消费都按同一组坐标进行，读到一个 P 只需要一个标量定义。运行 `--linalg-fuse-elementwise-ops` 和规范化后，[同一个区域](../../../../../examples/mlir/tensor-compiler/scheduling/results/inline.mlir)里能看到

```mlir
%2 = arith.addi %in, %c1_i32 : i32
%3 = arith.muli %2, %2 : i32
linalg.yield %3 : i32
```

两个乘法操作数共用 `%2`。原来在两次遍历之间传递的张量 P 消失了。若生产者在转置坐标上定义结果，还要把消费者读下标换回生产者所用的坐标，才能决定该代入哪个标量。

## 结果的一项要靠一整条归约

现在把生产者换成矩阵乘法。若把“加偏置”塞进每次更新部分和的区域，就会在 k 的循环中加 K 次偏置。K 为 0 时一次也不会加。第 46 章的定义却要求无论 K 是多少，每个输出都在累加完成后加一次。

[分块融合的结果](../../../../../examples/mlir/tensor-compiler/scheduling/results/each.mlir)仍然保留两个结构化操作。在每个空间块内，`linalg.matmul` 先从 D 的相应片段开始算完整的 C 块。接下来的 `linalg.generic` 才读取这个块和相应几列的偏置。此处移动的是一块完整计算的位置，两个标量区域仍然分开。

## 同一个 C 走向两个出口

先看 `@last` 的结尾。沿返回值找两层 `scf.for`，内层 `tensor.insert_slice` 要写入的是加完偏置的块。再追局部加法的输入，能找到内层乘法。往上查循环之前的代码，已经不需要完整的 C。

再看 `@both`，从 `return %4, %6` 分两路往回走。`%6` 仍然是那两层循环。`%4` 则直接来自循环外的完整矩阵乘法。即使最后一列偏置全为零，调用者仍有权分别修改 C 和 Z。

<Exits />

这就是[第 46 章](./sharing.md)中“各块重算、另外保留完整 C”的真实版本。这里特意把加法读取的 C 和它要写的目标分开，才让该融合路线看见直接的切片。第 49 章会从原始输入出发，逐步重现这个选择。先记住一个区别。语义上必须交付 C，生成两套乘法却是**这份实现的决定**。第 50 章将拿另一条生成路径比较。

这些推导一直假定块间没有会被打乱的读写。接下来回到第 45 章，共用一块可变存储时，同样的两行三列还安全吗？
