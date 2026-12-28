---
title: 尾部的动态路径、哨兵与保护页
description: 证明余块内部的一段向量代码不会执行，分别检查越界写和超出末端的读取。
keywords: 余数循环、控制流、哨兵、保护页、mprotect、错位、内存安全、越界读取
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 尾部的动态路径、哨兵与保护页

打开 [split 的汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/split.s)和[向量化报告](../../../../../examples/mlir/tensor-compiler/vectors/results/remarks.txt)。主循环明明已经由我们写成四路，LLVM 为什么还报告宽度 4、交错 2 的向量化？如果再看 [split.ll](../../../../../examples/mlir/tensor-compiler/vectors/results/split.ll)，会发现一件更奇怪的事。那段每轮推进八项的 `vector.body` 出现在**余块**一侧。

## 从一条边带入前提

仍然从包装函数开始。[手写版本](../../../../../examples/mlir/tensor-compiler/vectors/inputs/split.mlir)把长度 N 分成四的倍数 E 和不足四项的余块。优化后的 `%3` 是 `and i64 %.unpack6.unpack, -4`。按位与 −4 清掉最低两位，因而对所有合法长度，

$$
E=\texttt{\%3}=4\lfloor N/4\rfloor,\qquad 0\le N-E\le 3.
$$

读到 `.preheader.i`，先别跳过那里的相等测试。若 $N=E$，函数直接退出。所以凡是落到下列基本块的调用，已经有了更强的条件 $1\le N-E\le 3$。

```llvm
%16 = or disjoint i64 %3, 1
%smax = tail call i64 @llvm.smax.i64(i64 %.unpack6.unpack, i64 %16)
%17 = sub i64 %smax, %3
%min.iters.check = icmp ult i64 %17, 8
```

E 的最低位是零，或上 1 等于 $E+1$。又因为进入这条边时 $N\ge E+1$，两个数取大得到 N。于是 `%17` 恰好是 $N-E$。它最多为 3，与 8 做无符号小于比较恒为真。接下来的分支在这个条件为真时直接选中标量路径，连地址差的结果都不会改变选择。

这段八项循环确实存在于优化产物中，但**本接口没有一次合法调用能进入它**。主循环的四路算术另有来源，在[交给优化器之前](../../../../../examples/mlir/tensor-compiler/vectors/results/split-in.ll)就已出现。长度 11 做两组四项，末尾再做三次标量计算。

## 哨兵能发现多写，难以发现多读

以上推导回答了哪条路径可达。还有一件事要独立检查。假如最后三项的实现偷偷多读一个数，随后只写三个正确结果，输出对照会发现吗？

[调用者的第一组检查](../../../../../examples/mlir/tensor-compiler/vectors/line.c)在 64 字节对齐的数组里各留一段有效区，将 x 和 y 的起点各自移动 0、1、2、3 个 float。每种长度有 16 种组合。调用后检查所有输出、有效区两侧的哨兵和整个输入。若多写的结果改变了哨兵，就能当场发现。可只读了一次哨兵，它还保留原值。

## 让越过右端的访问落到保护页

第二组检查为每个数组映射相邻两页，第二页用 `mprotect` 设为 `PROT_NONE`。把最后一个有效浮点数放在第一页末尾，输入页初始化后再设成只读。长度为 3 时，若从首项发出普通的连续四项加载，就会越过页边界，访问第四项会触发保护错误。

[本次运行](../../../../../examples/mlir/tensor-compiler/vectors/results/tails.txt)的四个版本都通过了 18 种长度的错位检查和长度 1 到 33 的保护页检查。零长度也在第一组里。保护页只守住这些运行中的特定边界，无法检测同一可读页里的所有非法访问。一般长度为什么安全，仍要靠第 51 章的区间证明和每一级对掩码的正确实现。
