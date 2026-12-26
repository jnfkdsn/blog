---
title: MemorySSA 的版本图与内存合流
description: 从条件写入推导 MemoryDef、MemoryUse 和 MemoryPhi，比较同一张图上针对不同区域的查询。
keywords: MemorySSA、内存 SSA、内存版本、MemoryDef、MemoryUse、MemoryPhi、liveOnEntry
---

# MemorySSA 的版本图与内存合流

在[传统编译原理](../../traditional-compiler/optimization/memory-ssa.md)中，我们从 LLVM 打印结果读过下面这段程序。本章反过来，从控制流构造那张图，再实现一项按地址范围查询的算法。

```text
A    *a = 7
C    if change goto W else J
W    *b = 9
J    x = *a
Z    return x
```

如果每个对象各有一条 SSA 链，我们需要在 W 决定它究竟给哪些对象定义了新值。现在偏偏还不知道 b 能否指到 a。可以先把**整份内存的状态**看成一个变量 M。每个可能改变内存的操作都从旧 M 出发，产生新版本。

## 一条写入为什么还要引用旧版本

令 $M_0$ 代表函数入口已经存在的状态，叫作 `liveOnEntry`。A 写入后得到 $M_1$，W 写入后得到 $M_2$。即使 `*b = 9` 根本不读旧的 b，它也没有定义别处的值。若在 $M_2$ 中查询未受影响的字节，还得能接着查 $M_1$。所以每个 **MemoryDef** 都有来处。

进入 J 有两种可能。从 C 直接来，当前版本为 $M_1$。从 W 来，当前版本为 $M_2$。在入口引入 **MemoryPhi**，按实际走过的前驱边选择版本。读产生标量 x，只使用内存，不为后继产生新状态，记作 **MemoryUse**。

```text
A    M1 = Def(M0)           写 a
W    M2 = Def(M1)           写 b
J    M3 = Phi(C:M1, W:M2)
     Use(M3)                读 a
```

这些编号存在于分析结果中。运行时无需为每个版本拷贝一份内存。一个既读又写的调用也可以只用一个 Def 表示，它对旧内容的读取由效果查询说明。

## 用同一张图查询两个位置

<script setup>
import VersionWalk from './VersionWalk.vue'
</script>

<VersionWalk />

先保持 a、b 分离，查询 a。经 C 找到 A。经 W 的路径先遇见写 b 的 $M_2$，但这项写与查询无关，还可以继续追到 A。两路都找到同一个写入者。

保持图和别名条件不变，改查 b。经 W 有明确的写入，经 C 的路径甚至会一直退回入口。这里入口的意义是“本函数内没有找到能解释这些字节的写入”，不能把它解释成 b 为零。

再让 a 和 b 可能重叠。即使仍查 a，也不能直接越过 W。**版本图决定去哪里找，别名和效果信息决定遇到哪个节点可以继续走。**

## 内存合流与标量 φ 的区别

普通的标量 φ 已经知道每条边给这个标量带来的定义。这里的内存合流只说明整份状态可能沿两路而来。对某些字节，两路最后的写入其实相同。对另一些字节，它们可能不同。一次四字节读甚至可以同时含有来自两个写入的字节。

本章先保留未按位置优化的结构，再单独做查询。[LLVM 14 的 MemorySSA](https://releases.llvm.org/14.0.0/docs/MemorySSA.html)还会把某些查询结果直接反映在使用关系上。读它的打印结果时，需要知道看到的是哪一步。
