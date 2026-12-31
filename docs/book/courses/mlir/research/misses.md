---
title: 从传播事实区分分析缺口与改写缺口
description: 把漏掉的十八处比较逐项分类，在不改变事实的条件下推导还能恢复多少次优化。
keywords: 优化诊断、抽象域、阈值、整数范围分析、InferIntRangeInterface、谓词蕴含、漏优化
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Threshold from './Threshold.vue'
</script>

# 从传播事实区分分析缺口与改写缺口

从[本次求解记录](../../../../../examples/mlir/research/results/states.txt)抽三行。每个名字的后两个数字是限幅上界和阈值。`below` 表示值严格小于 100，`any` 表示没有获得这项保证。两者都在描述有符号数。

```text
direct_98_99   final lhs=below rhs=below keep
direct_99_101  final lhs=below rhs=any   keep
direct_100_101 final lhs=any   rhs=any   keep
```

三处实际都可以替换。假设现在只准改[消费事实的规则](../analysis/consumer.md)，禁止回溯限幅、增加状态或重求一次。它能看到左侧的抽象值，还能从右侧 SSA 定义读出整数常量 $t$。能挽回哪一行？

## 用同一个抽象值制造反例

`below` 允许的最大值是 99。只知道这个状态，想为每个相容的 $y$ 保证 $y<t$，充要条件是 $99<t$。充分性来自传递性，必要性取 $y=99$ 即可。`any` 甚至允许最大的有符号整数，任何同位宽的阈值都不能使比较恒真。

<Threshold />

第一行右边虽然也是 `below`，两个都小于 100 的值之间却没有固定次序。即便知道右边恰好是 99，左侧仍允许 99。换成 `direct_99_99`，左侧状态和右侧常量都相同，结果却可能为假。要区分这两个程序，必须从别处取得更精确的信息。

第二行其实足够。左侧至多 99，自然小于 101。[现有改写](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)却要求阈值**等于** 100，因而一律保留。第三行连左侧的 `below` 都没有。此时只改成接受更大的阈值也无济于事。

## 固定分析精度时，最多还能消去多少比较 {#一个可以精确计算的改进上限}

只看上一节已经有上界来源的三种路径，在每条路径上分别数。表内列出符合条件的上限 $u$。

| $t$ | 已消除 | 可再利用 | 缺信息 |
|---:|---|---|---|
| 99 | 无 | 无 | 97、98 |
| 100 | 97–99 | 无 | 无 |
| 101 | 无 | 97–99 | 100 |

每条路径多三处，一共可以从 9 提高到 18。再往上，原有观察已经不足。这里给出的是限定可见信息后的推导，表中 18 处并非另一个 Pass 的实测成绩。若允许改写直接再问一次 `my.clamp` 或查 `minsi` 的常量输入，禁止回溯的假设就变了。

对照上游[范围推断实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/InferIntRangeInterfaceImpls.cpp)，`MinSIOp` 交给 `inferMinS`，`CmpIOp` 通过 `evaluatePred` 判断两个区间的关系。例如 $[-4,98]$ 和单点 $[99,99]$，左侧最大值小于右侧最小值，比较结果只剩 1。[整数范围优化](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/Transforms/IntRangeOptimizations.cpp)可以把这种单点结果变成常量。区间的精度在第一行确实派上了用场。

## 区间也会漏掉事实

把同一个 Pass 用到[第 26 章的六个函数](../../../../../examples/mlir/scalar-compiler/analysis/inputs/minimum.mlir)上。它和已有的双侧传递规则都找到四处，[两者都没消除 correlated](../../../../../examples/mlir/research/results/meet.txt)。两条路径分别给 $(99,100)$ 与 $(100,99)$，最小值总是 99。分别给两个变量记 $[99,100]$ 后，两个都等于 100 的组合也被允许。再精确地实现单变量取最小值，都无法排除这个组合。

现在可以区分三个不同的研究目标。把已有事实用得更充分，记录更精确的单值范围，以及保留两个值的路径关联。它们各自有一份能表明改进是否必要的程序。
