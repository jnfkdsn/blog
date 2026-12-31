---
title: 状态订阅与工作项的重新入队
description: 重放一次迟到的回边贡献，区分按使用链通知和按程序点显式订阅。
keywords: useDefSubscribe、getOrCreateFor、WorkItem、程序点、依赖登记、重访
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import TraceSteps from './TraceSteps.vue'
</script>

# 状态订阅与工作项的重新入队

把步长 8 的版本交给求解器。让它在处理按位与时多打印一行，写出当时知道的左操作数性质。

```sh
"$opt" inputs/stride.mlir --course-multiple --course-solve --course-trace
```

[实际记录](../../../../../examples/mlir/scalar-compiler/analysis/results/step8.txt)里有两行 `use`。同一条 `andi`，第一次看见 `multiple`，第二次看见 `any`。哪一行给了它第二次机会？

<TraceSteps />

图按本版本的输出顺序显示。`use` 是 `Forward` 处理这条普通操作的记录。`notify` 是另一份只作观察的分析 `Watch` 被调度后读到的状态。两者都来自同一次求解，没有哪条 `notify` 回调直接调用了 `Forward`。

## 沿 SSA 使用链通知

[前向基类](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L121-L163)在调用普通操作的转移前，逐个取操作数的格，同时执行 `operandLattice->useDefSubscribe(this)`。以 `%t` 为例，格中登记的是这份分析。将来状态变化时，才沿 `%t` 的使用链找出具体操作。

把步长 8 的回边再走一遍。`%next` 不能保证低四位为零。块参数原来是 $M$，合入 $\top$ 得到 $\top$，格报告 `Change`。[`AbstractSparseLattice::onUpdate`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L30-L41) 枚举 `%t` 的用户，其中就有 `%low = arith.andi %t, %mask`。交给队列的是

```text
(andi 后面的程序点, Forward 实例)
```

等这个工作项出队，前向基类从程序点回到 `andi`，重新取得两项输入。左侧已是 $\top$。这就解释了第二行 `use`。实际发生的是同一条 IR 被分析了两次。具体调用可能根本不进入循环体。

## 没有 SSA 使用边时，分析如何订阅状态变化 {#让没有使用边的读者也能重访}

`Watch` 是一段 C++，在 IR 里没有一条“打印整除性”的操作。它怎样得到消息？看 [Watch 的初始化](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)，把其中两次读取并排放在一起。

```cpp
r.initial = getOrCreate<State>(x)->getValue();
r.last = getOrCreateFor<State>(getProgramPointAfter(op), x)->getValue();
```

第一句只复制一份事实。第二句多给一个程序点。[`getOrCreateFor`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlowFramework.h#L577-L605) 除了取得 `x` 的状态，还把“这个程序点和当前分析”登记到状态的依赖集合里。发生变化后，通用的 [`AnalysisState::onUpdate`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlowFramework.h#L472-L506) 就可以把它重新排入队列。此处程序点相同，工作项里的分析却是 `Watch`。

第一次快照是 `empty`，两次回调分别读到 `multiple`、`any`。`Watch::visit` 每次只更新 `last`，所以最后能同时对照最早的读数、最后的读数和求解器中的最终状态。删掉登记，只在初始化时查一次，便可能一直保存 `empty`。更危险的做法是保存第一份非空答案后就不再更新。那样会把真正返回 8 的调用误判成返回 0。

## 回边合流为何没有再次触发通知 {#有一行没出现-原因是什么}

把步长换成 16，看[另一次记录](../../../../../examples/mlir/scalar-compiler/analysis/results/step16.txt)。入口贡献已经把头部提升到 $M$。回边再次送来 $M$，合流结果没变，不会因这次合流再发一轮通知。这里不需要给每个使用者发送“我已经看过第二条边”的消息。使用者订阅的是**状态变化**。

队列里保存的是去哪里重算，取值发生在回调执行时。如果两次状态变化先后发生，排在后面的访问可能只看到最新值。因而不能仅根据回调次数还原每一项中间状态，更不能从某次回调是最后一行日志，推出此刻可以一边求解一边改写。
