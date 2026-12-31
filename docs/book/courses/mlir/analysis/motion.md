---
title: 循环不变量外提怎样改变执行次数
description: 跟随 LICM 的工作队列，逐项核查操作数、可推测性和可观察的调用次数。
keywords: 循环不变代码外提、LICM、LoopLikeOpInterface、moveLoopInvariantCode、循环不变量外提、可推测执行、循环不变式外提
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import LoopMotion from './LoopMotion.vue'
</script>

# 循环不变量外提怎样改变执行次数

[第 11 章](../rewriting/speculation.md)问过，循环一次也不执行时，编译器能不能提前做除法。这次把除法放回一串互相依赖的操作。若只在循环入口给每条操作判一次“输入都来自外部吗”，连可以移动的那条除法都会漏掉。

```mlir
%r = scf.for %i = %zero to %n step %one iter_args(%v = %seed) -> (i32) {
  %a = arith.addi %x, %two : i32
  %q = arith.divsi %a, %two : i32
  %u = arith.divsi %x, %d : i32
  %seen = func.call @outside(%q) : (i32) -> i32
  %sum = arith.addi %u, %q : i32
  %s = arith.addi %v, %sum : i32
  scf.yield %s : i32
}
```

[完整输入](../../../../../examples/mlir/scalar-compiler/analysis/inputs/motion.mlir)把初值设成 0，`%two` 是常量 2。每轮计算两份商，把第一份交给 `outside`，再把两份商都加到旧的累积值上。两份商的数值都不随轮次变化。若做三轮，能省下哪些重复工作？

## 移动一个定义，再看它的使用者

[通用的循环不变量外提实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/LoopInvariantCodeMotionUtils.cpp#L59-L115)从 `LoopLikeOpInterface` 取循环区域，把体内顶层操作放进队列。当前操作要通过两项检查。

- 允许提前求值。这里采用 `isMemoryEffectFree(op) && isSpeculatable(op)`。
- 移出以后仍能取到所需的输入。[`canBeHoisted`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/LoopInvariantCodeMotionUtils.cpp#L31-L57) 会检查嵌套操作的使用，整体一起带走的内部定义可以留在内部，来自外面的捕获值则必须在循环之外就可用。

`%a` 的输入 `%x` 和 `%two` 都在循环外。无标志的整数加法满足第一项检查，于是定义移到循环之前。此时 IR 已经改变。再查 `%q` 引用的 `%a`，它也是循环外的定义了。

实现把移走的操作在循环体顶层的使用者重新放入队列。这样，已看过的使用者也有机会重新接受检查。本例按书写顺序先遇到 `%a` 后遇到 `%q`，首次看到 `%q` 时就能用上新位置。队列里若又遇到已移出的操作，检查它的父区域便能跳过。

## 第二份商为什么留在循环里

`%u` 两个输入一开始就在外面。障碍是另外一项检查。[`arith.divsi` 的可推测性实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L665-L678)需要从除数排除零和负一。后者来自最小有符号整数除以负一的溢出。对常量 2 两条都成立，对任意形参 `%d` 却没有这种依据。即使真有某个调用者总传 2，当前检查也没有接收这份调用约束。

`%seen` 的结果无人使用，参数 `%q` 现在也已移出。若把调用挪到循环前，原先的零次或多次调用会一律变成一次。再看后面两项加法，第一项依赖留在体内的 `%u`，第二项还需要每一轮的 `%v`。这三处各有各的理由留在原地。

<LoopMotion />

[变换后的 IR](../../../../../examples/mlir/scalar-compiler/analysis/results/licm.mlir)把 `%a` 和 `%q` 放到了 `scf.for` 的前面。[CPU 记录](../../../../../examples/mlir/scalar-compiler/analysis/results/execution.txt)也保留了两个很有用的端点。零轮时 `%d = 0`，原程序和实际生成的程序都没有执行动态除法，正常返回 0。三轮时结果是 21，调用日志里有三个 4。只对比整数返回值会漏掉把调用次数从三改成一的错误。

## 把三种变换放回同一条除法

固定候选为 `arith.divsi %x, %d`，连除数的取值范围也不改。

| 所处环境 | 变换要做什么 | 有决定作用的证据 |
| --- | --- | --- |
| `@dominating` 右块 | 复用旧商 | 同一输入在支配位置已有结果，后一次求值没有独立效果 |
| `@unused` | 删掉这次求值 | 商无人使用，源程序有定义时没有必须保留的行为 |
| `@loop` | 提前到循环前 | 输入可用，仍缺少在新增路径上执行除法的保证 |

前两行都接受任意动态除数。由此推不出第三行也应该接受。决定能否优化时，先找出哪些执行上多做了一次、少做了一次，或者用另一个结果代替了一次求值。接下来要做的比较简化还会更进一步。即使程序中从来没有算过同样的比较，分析也可能证明它每次都只会得到真。
