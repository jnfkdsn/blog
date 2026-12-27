---
title: 块参数、沿边使用与活跃性分析
description: 手算一次 LiveIn 和 LiveOut，改变合流处的一个输入，比较旧集合和重算结果。
keywords: Liveness、LiveIn、LiveOut、活跃变量分析、分支实参、失效
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import LiveSets from './LiveSets.vue'
</script>

# 块参数、沿边使用与活跃性分析

左块要把 `%a` 交给合流块。查询 `getLiveOut(left)` 却发现集合里有 `%x`，没有 `%a`。沿着边传走的值怎么会不活跃？

关键在于要查的时刻。[上节的程序](./dominance.md)中，左块的最后一条操作是 `cf.br ^join(%a : i32)`。分支执行前必须有 `%a`，分支自己就使用了它。分支执行后，合流块用的是自己的参数 `%v`。这两个名字可以代表同一个数，在 MLIR 的活跃集合里却是两个不同的 `Value`。

## 在终结操作两边分别记账

对一个块 $B$，把进入时仍需从外部取得的 SSA 值记为 $\mathrm{IN}(B)$。在块执行完以后，若沿某条后续路径还要使用一个值，它就属于 $\mathrm{OUT}(B)$。对于这里的平坦控制流，记 $\mathrm{DEF}$ 为本块参数和操作结果，$\mathrm{USE}$ 为块里使用却没有在块中定义的值。

$$
\begin{aligned}
\mathrm{OUT}(B)&=\bigcup_{S\in \mathrm{succ}(B)}\mathrm{IN}(S),\\
\mathrm{IN}(B)&=\mathrm{USE}(B)\cup(\mathrm{OUT}(B)\setminus\mathrm{DEF}(B)).
\end{aligned}
$$

实参的使用已经记在分支所在的块里。若熟悉把 $\phi$ 的使用单独记到边上的算法，这里不要把实参再算一次。分支的两个后继即使只执行其一，只要有一边还要使用某个值，保存它就可能是必需的，所以合并用并集。

从 `^join` 开始。这个块没有后继。`%v` 与 `%s` 在本块定义，只有 `%x` 需要从外面取得。于是两侧前驱的出口都要保留 `%x`。左块计算 `%a` 时还用了 `%one`，右块的分支也要把 `%one` 当实参传出去。

<LiveSets />

## 改掉最后一次使用

现在将 `%s = arith.addi %v, %x` 改成 `%s = arith.addi %v, %v`。这次刻意改变了函数的计算。`x=3` 时两路从 7 和 4 变成 8 和 2，方便检查是否改到了预期位置。

从合流点倒推，`%x` 在这里已经没有使用，两条前驱的出口都不必保留它。右块也不再需要它，只有左块算 `%a` 仍要用它。下面是[实际查询](../../../../../examples/mlir/scalar-compiler/analysis/results/availability.txt)的节选，三位数字依次对应左块、右块和合流块。

```text
original x.in(left,right,join)=111 x.out(left)=1
snapshot x.in(left,right,join)=111 x.out(left)=1
rebuilt  x.in(left,right,join)=100 x.out(left)=0
```

中间一行在编辑后仍然访问先前构造的 `Liveness` 对象。`%x` 本身还在，块也都在，查询能正常返回。错误在于旧集合回答的是修改前的问题。最后一行重新构造分析，才得到手算的结果。[第十四章的失效机制](../rewriting/invalidation.md)管理的是交给缓存的分析。这里直接在局部变量里持有的对象，何时放弃由这段 C++ 自己决定。

## 一个嵌套使用属于哪个块

[MLIR 的块级活跃性实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/Liveness.cpp#L27-L118)会看进嵌套区域。若在左块里定义 `%a`，又在同一块的一条 `scf.if` 内使用它，沿这次使用向外找到当前区域里的所属块，仍然是左块。操作嵌套深了一层，并没有单独构成左块以外的使用。反过来，区域内部新定义的值也不应成为外层块的入口需求。

活跃集合跟踪的是程序里还有哪些使用。保留一个 memref 值，可以让后面再次拿到同一个缓冲区。这个集合无法告诉我们缓冲区的内容是否还和上次一样。
