---
title: Triton AxisInfo 的连续性合流与组首整除性
description: 从新出现的组首 18 推导连续组缩短时的整除性，核对 Triton 的 select 和区域合流。
keywords: Triton、AxisInfo、contiguity、divisibility、连续性、整除性、select、分组
---

# Triton AxisInfo 的连续性合流与组首整除性

一个条件在两列整数偏移之间选择整列。

```text
A     0  1   4  5
B    16 17  18 19
```

A 可以按相邻两项分组，每组内递增 1，每组的第一项都是 4 的倍数。B 从 16 开始连续四项，唯一的组首是 16。选择后仍能保证每两项连续。既然 4 和 16 的最大公约数是 4，能否承诺每组都从 4 的倍数开始？

<script setup>
import GroupStarts from './GroupStarts.vue'
</script>

<GroupStarts />

看 B 的第三项。18 一直在那里，只是按四项分组时没人要求它满足组首的条件。按两项分组后，它成了新的组首，4 的保证便不成立了。

## 连续性决定整除性要检查哪些位置

沿一个轴用 $(c,d)$ 表示以下保证。长度为 $c$ 的组从下标 $0,c,2c,\ldots$ 开始。组内第 $r$ 个偏移为 $x_{kc+r}=x_{kc}+r$，其中 $0\le r<c$。每个 $x_{kc}$ 都可被 $d$ 整除。这里采用完整分组、正的二次幂参数和无回绕的整数偏移。

若两边的连续长度是 $c_A,c_B$，取 $g=\gcd(c_A,c_B)$。因为 $g$ 整除两种旧长度，从下标 0 重新分成 $g$ 项一组，不会跨越旧边界。每个小组内部仍然连续。

在原来较长的一组中，新组首为

$$
x_{kc},\quad x_{kc}+g,\quad x_{kc}+2g,\ \ldots
$$

任何能同时整除原组首和 $g$ 的数，必然整除所有新组首。反过来，只要旧组确实被切成至少两组，前两个新组首相差 $g$，共同因子就必须整除这个差。于是可以保留的共同保证为

$$
d'=\begin{cases}
\gcd(d_A,d_B)&c_A=c_B,\\
\gcd(d_A,d_B,g)&c_A\ne c_B.
\end{cases}
$$

第一行没有新增组首。若两边都已经按两项分组，且各自的组首均为 16 的倍数，直接把整除性压到 2 会白白丢掉信息。公式算的是从给定保证推出的结果。若输入本来就少报了某项整除性，具体数组仍可能满足更强条件。

## 在两个不同的 IR 位置查同一项保证

[实验输入](../../../../../examples/program-analysis/project/framework/groups.mlir)给参数 `%a` 声明连续性 2、整除性 4。A 是一个满足声明的实例，编译器并未见到那四个具体数。`%b` 由 `tt.make_range` 生成。标量 `i1` 一次选中整列，程序分别写成 `arith.select` 和 `scf.if`。

[打印结果](../../../../../examples/program-analysis/project/results/axis.txt)中，`%b` 是 $(4,16)$，`%selected` 和 `%joined` 都是 $(2,2)$。在 Triton 3.8.0 中，[区域合流用的 join](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Analysis/AxisInfo.cpp#L1344-L1358) 和 [select 的传递规则](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Analysis/AxisInfo.cpp#L946-L974)都调用[由连续性计算整除性的函数](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Analysis/AxisInfo.cpp#L41-L62)。上面的推导对应两侧都有确定分组信息的分支。

若条件是逐元素的张量，仅知道两个输入分别连续就不够。第一项取 A 的 0，第二项取 B 的 17，它们不再相邻。这时还要看条件连续多少项保持相同，代码里使用了 `condConstancy`。控制流只能选一整列时没有这项额外限制。

这里运行的是独立的 `triton-opt` 分析。前面的 MLIR 小程序只用来研究区域传值，没有把它编译成这个内核。现在知道了偏移的性质，离一次真正的宽读取还差基址、元素宽度、行跨度和有效元素。第 35 章先在能执行的标量程序上做一次完整改写，最后再[审查这次成组读取](../gather/width.md)。
