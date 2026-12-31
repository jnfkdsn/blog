---
title: 可跳过的区域与 scf.if 展开
description: 从一次带调用的条件执行，检查跳过路径的值、调用次数和展开顺序。
keywords: 可选条件、scf.if、inlineBlockBefore、scf.yield、区域展开、控制流
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import ScopePaths from './ScopePaths.vue'
</script>

# 可跳过的区域与 scf.if 展开

给 `my.scope` 增加第二个、可选的 i1 操作数。没传条件时，仍然执行一次。传了真也执行一次。只有传了假才跳过整个区域，并把最初的输入作为结果。

```mlir
%r = "my.scope"(%x, %c) ({
^bb0(%v: i32):
  %seen = func.call @outside(%v) : (i32) -> i32
  %two = arith.constant 2 : i32
  %sum = my.add %v, %two : i32
  my.yield %sum : i32
}) : (i32, i1) -> i32
```

[测试调用者](../../../../../examples/mlir/scalar-compiler/../ir-construction/src/runtime.c)会记下 `outside` 收到的每个整数。返回的 `%seen` 没有使用者，调用本身仍然能被观察。下面固定 `%x = 5`。先在有条件的两条路径间切换，再把加数调成零。

<ScopePaths />

## 用已知控制流实现这份语义

[expandScope](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)把 `my.scope` 改写成带一个结果的 `scf.if`。可以先只写两条出口。

```mlir
%r = scf.if %c -> (i32) {
  // 原区域体，入口参数改用 %x
  scf.yield %sum : i32
} else {
  scf.yield %x : i32
}
```

条件缺席时补 `true`。假分支没有区域体的副本，直接交还输入。真分支要把原来隔离的单块搬进去。`scf.if` 的真分支没有接收 `%v` 的入口参数，它允许引用外层支配这个位置的 `%x`。因此调用 `inlineBlockBefore` 时给旧块的参数传入替换值 `ValueRange{scope.getInput()}`，旧的 `%v` 用处全部接到 `%x` 上。随后把旧终结操作换成 `scf.yield`，用 `scf.if` 的结果替换旧操作。

这里有两件有助于核对的细节。原来的 `my.yield` 可能直接交出入口参数，所以要在映射参数以后读取它现在交出的值。实现又按后序处理嵌套操作，在搬动块之前，里面的 `my.add` 已经变成 `arith.addi`。在[实际展开](../../../../../examples/mlir/scalar-compiler/dialect/results/scope.mlir)里可以逐条找回这些位置。

## 无条件执行区域再选择结果，会改变什么行为 {#只比较结果会漏掉什么}

若总是先执行区域，最后用 `arith.select` 从加法结果和原输入中选一个，对上面这段总能返回的测试代码，整数结果也会正确。可是在假分支上，多调用了一次 `outside`。

[把加数改为零](../../../../../examples/mlir/scalar-compiler/dialect/results/same.mlir)，两条路径的返回值彻底相同。[CPU 记录](../../../../../examples/mlir/scalar-compiler/dialect/results/execution.txt)的末两行却分别是 `5 []` 和 `5 [5]`。保留调用顺序和次数依然有意义。这个版本也解释了为什么稍后给分析算法画控制流边时，不能用“两个出口的值相同”为由抹去执行上的区别。
