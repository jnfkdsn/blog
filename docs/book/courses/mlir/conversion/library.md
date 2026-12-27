---
title: 限幅展开、外部库调用与返回值摘要
description: 在同一对比较上改变运算的可见性，用一条明确的库函数约定恢复优化依据。
keywords: visitExternalCall、库调用、函数摘要、跨过程分析、降级时机、分析精度
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 限幅展开、外部库调用与返回值摘要

既然最终要把限幅降低，为什么不一开始就降低？把问题缩到方言实验中的 [`@known` 和 `@border`](../../../../../examples/mlir/scalar-compiler/dialect/inputs/bounds.mlir)。它们都先把输入限到某个区间，再把结果与 100 比较，返回一个 0 或 1。两处的上界分别是 99 和 100。

对同一项数学运算，交给分析器两种下层表示。第一种把 `my.opaque_clamp` 展开为整数最大、最小值。第二种在相同位置改用[两个外部调用](../../../../../examples/mlir/scalar-compiler/conversion/inputs/library.mlir)，实现放在独立编译的 [library.c](../../../../../examples/mlir/scalar-compiler/conversion/library.c) 里。

## 什么时候可以重新推出来

看[整数版](../../../../../examples/mlir/scalar-compiler/conversion/results/inline.mlir)。最后一条 `minsi` 的一个操作数始终不超过 99 时，即使另一个操作数完全未知，两者的较小值也必然小于 100。已有的最小值转移规则足以得到 `below`。所以在这一版上，即使先展开再分析，仍能消除 `@known` 的比较。

在[只有声明的版本](../../../../../examples/mlir/scalar-compiler/conversion/results/opaque.mlir)里，求解器只能看见 `func.call @clip99`。函数名对人很有暗示性，但声明允许返回任意整数。实际交给链接器的两个实现都很短，编译这份模块时却没有它们的函数体。两处比较都要保留。

## 用一个能逐项核实的摘要恢复依据

现在额外承诺，实际链接的 `clip99(i32) -> i32` 每次正常返回都严格小于 100。对照 C 源码，输入小于 −4 返回 −4，大于 99 返回 99，其余原样返回，三种情况都满足。这个关于函数的一般事实就是当前分析所需的**摘要**。

在 [Forward::visitExternalCall](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp) 中，只有显式传入 `--course-library99`，遇到签名符合的直接调用，且当前分析的确在问上界时，才向结果格加入 `below`。其他调用继续按保守方式处理。求解器并未自行读懂 C。若链接到了另一个同名实现，使用这条选项的人必须重新确认前提。

| 分析所见 | `@known` | `@border` |
|---|---|---|
| 整数展开，启用最小值规则 | 消去比较 | 保留 |
| 只有库声明 | 保留 | 保留 |
| 库声明和上述摘要 | 消去比较 | 保留 |

[第三份输出](../../../../../examples/mlir/scalar-compiler/conversion/results/contract.mlir)里 `@clip99` 的调用本身还在。知道返回值的范围，不意味着可以删除可能有事件的调用。单独验证了返回值摘要，也不足以证明用这个库函数替换原限幅是正确的。这里还得对照两个 C 函数的每一段值和无外部事件的性质。

三条路都做了本机结果核对。它们说明了在什么信息条件下能找回证明。要选择优化实际安排在哪一层，还得考虑摘要维护、其他消费者与编译开销。单看[这六行分析结果](../../../../../examples/mlir/scalar-compiler/conversion/results/library.txt)排不出速度名次。
