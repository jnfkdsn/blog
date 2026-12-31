---
title: 零次循环与整数除法的可推测性
description: 比较除以 2、−1 和参数的循环外提，分清语义允许的范围与接口实际采用的证据。
keywords: LICM、arith.divsi、未定义行为、isSpeculatable、零次迭代
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

<script setup>
import DivisionPaths from './DivisionPaths.vue'
</script>

# 零次循环与整数除法的可推测性

[循环不变式外提](../../program-analysis/motion/invariants.md)可以把每次迭代都相同的计算移到循环之前。来审一段最容易认出不变式的程序。`%x` 和 `%d` 都是函数入口参数，循环里没有一次写入。

```mlir
%r = scf.for %i = %lo to %n step %step iter_args(%s = %zero) -> i32 {
  %q = arith.divsi %x, %d : i32
  %t = arith.addi %q, %s : i32
  scf.yield %t : i32
}
```

`%lo` 为 0，`%step` 为 1，累加器初值为 0。本节只取非负的小上界。当 $n>0$ 且除法有定义时，每次的商都是同一个整数 $q$。执行完 $i$ 次迭代，两版的累加值同为 $i q$ 的低 32 位。这对照了把多次除法缩为一次的情形。

## 循环执行零次时，外提为何会引入一次除法 {#从零次变为一次}

当 $n=0$ 时，原来连第一次除法都没有。若 $x=1,d=0$，原程序返回 0。外提后会先求 `1 / 0`。[arith.divsi 的语义](https://mlir.llvm.org/docs/Dialects/ArithOps/#arithdivsi-arithdivsiop)对这次执行没有定义。不能指望“最终没用这个商”让已经执行过的除法消失。

<DivisionPaths />

去掉零除数还差一个边界。最小的有符号 `i32` 是 $-2^{31}$，除以 $-1$ 得 $2^{31}$，比可表示的最大正数多 1。这次有符号除法同样没有定义。固定除以 2 则避开了两种危险。图按语义推演，遇到没有定义的情形不会真的执行该指令。

## 找到决定外提的那一行

把[输入](../../../../../examples/mlir/scalar-compiler/inputs/division.mlir)交给 `"$LLVM/bin/mlir-opt" inputs/division.mlir --loop-invariant-code-motion`。找到 `arith.divsi`，看它在 `scf.for` 前面还是里面。只改右操作数为 `%minus` 或 `%d` 再试。三个值在输入里都已有定义。

[循环工具](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/LoopInvariantCodeMotionUtils.cpp#L106-L115)既检查输入能否在循环外取得，也用下面这个条件筛选操作。

```cpp
return isMemoryEffectFree(op) && isSpeculatable(op);
```

对 [DivSIOp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L661-L676)，20.1.8 的查询检查右操作数能否排除 0 和 −1。当前函数没有提供能限制 `%d` 的事实。即使你只打算传 2，编译器也得为其他合法调用负责。

再想一个更强的假设。若已经知道 `%x` 总在 0 到 9 之间，固定除以 −1 完全有定义。刚才的查询只看右值，依然不会借用这个左值范围。要利用这条知识，需要把事实送到能作决定的变换里，或先改成另一种它能识别的表示。

## 删掉商的最后一处使用

现在把循环内的加法换成 `arith.addi %x, %s`。除法还在原处，结果却再也不读了。对这份**新输入**单独运行 `--canonicalize`。[实验记录](../../../../../examples/mlir/scalar-compiler/results/division.txt)分两列报告观察。

| 除数 | 商参加累加，LICM 是否外提 | 商无人使用，规范化后是否消失 |
|---|---|---|
| 2 | 是 | 是 |
| −1 | 否 | 是 |
| 函数参数 | 否 | 是 |

右列只需考虑原来有定义的执行。少算一个无人读取的、没有其他可见效果的商，这些执行仍保留原结果。左列的零轮反例却从一次有定义的返回引入了未定义行为。两个方向的证明义务不同。若源语言规定除零抛出可以捕获的异常，少算一次也可能改变所走的路径，必须重新检查这个前提。
