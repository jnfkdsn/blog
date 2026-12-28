---
title: Affine 映射中维度与符号的绑定
description: 从一条无法验证的内层循环出发，区分 SSA 可见性、维度位置与符号约束。
keywords: AffineMap、affine.apply、affine.for、dimension、symbol、AffineScope、仿射表达式
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# Affine 映射中维度与符号的绑定

想把一个矩阵程序切成小块，可以回到[第 37 章的结构化程序](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)切，也能在[已经生成的循环](../../../../../examples/mlir/tensor-compiler/buffers/results/loops.mlir)上切。两处能看见的东西不同。前者仍然写着矩阵乘法，后者给出了访问顺序。先研究后一种问题。假如循环体要读另一轮刚写出的数，怎样从下标算出哪两轮必须有先后？

为把这个问题交给分析器，先得告诉它哪些数在变，哪些量在整段分析中可以当作参数。Affine 方言把这些信息写进了循环边界与访问映射。一个很小的语法差别就能让它们显现出来。

## 同一个 %i，为什么不能直接作下界

只给矩阵的主对角线和右侧两条斜线赋值。第 i 行从第 i 列开始，最多写三项。先看这个会被拒绝的版本。

```mlir
#end = affine_map<(d0)[s0] -> (d0 + 3, s0)>
// 函数入口提供 %n、%a 和 %x
affine.for %i = 0 to %n {
  affine.for %j = %i to min #end(%i)[%n] {
    affine.store %x, %a[%i, %j] : memref<?x?xi32>
  }
}
```

在内层循环之前，`%i` 已经可用。把它交给 `affine.store` 也完全合法。[报错](../../../../../examples/mlir/tensor-compiler/scheduling/results/dependence.txt)却是 `operand cannot be used as a symbol`。问题出在 `= %i to`。这里单独写一个 SSA 值是一个缩写，解析成只有符号输入的恒等映射 `()[s0] -> (s0)`，相当于写了 `#bound()[%i]`。

[通过验证的版本](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/band.mlir)只要把这次绑定写成

```mlir
#start = affine_map<(d0) -> (d0)>
// 内层循环的开头
affine.for %j = #start(%i) to min #end(%i)[%n] {
```

两个恒等映射返回的数当然相同。区别在于调用者把外层归纳变量放进了圆括号里的**维度**位置。沿矩阵向下走，i 可以从 0 变到 1，再变到 2。若在分析整个循环巢时给 i 分配一个固定参数，就无法表达“第 2 行从第 2 列开始”。

## 一张映射怎样作用于 SSA 值

`#end` 自身没有捕获 `%i` 或 `%n`。它有一个维度、一个符号、两个结果表达式。写下 `#end(%i)[%n]` 才把实参按位置交给映射。取 n 为 5、i 为 3，两个结果是 6 和 5。接收结果的 `affine.for` 用 `min` 取 5，且上界不包含在内，故只写第 3、4 列。`#end` 自身并没有执行取小。

同样的语法也能只产生一个新值。例如 `affine.apply affine_map<(d0) -> (4*d0 + 1)>(%i)` 给出一个 `index`。把它再交给 `(d0) -> (d0 - 1)`，代入后只剩 $4i$。这样的复合让分析器有机会把分散在多个操作里的下标重新表示为原循环坐标的函数。

## 符号的作用域与表达式的范围

这里的“符号”指整数参数，与 `@band` 这样的符号表名字无关。函数入口的 `%n` 在不同调用之间可以不同。分析一次调用的循环巢时，所有点共享同一个 n。外层的 `%i` 虽然在某次内层循环中不变，却不是这个 Affine 作用域的符号。也不能把任意一次从内存读出的整数直接填到维度位置。

在这版[维度与符号检查](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L275-L414)里，有资格作符号的值也可以作维度。Affine 循环的归纳变量、用合格输入作 `affine.apply` 得到的值等可以作维度。判断还涉及定义位置、值的来源和使用处的作用域。仅有 `index` 类型和 SSA 支配关系还不够。

我们主要用常整数系数的线性组合加常数，也会用按正常数的整除与取余。例如 $i=4q+r$ 且 $0\le r<4$，就能用整数约束表示块号与块内位置。把 4 改成运行时的参数 s，等式里出现了两个未知量的乘积 $sq$。Affine 还允许书写某些这样的**半仿射**表达式。到本章末尾，会看到能写进 IR 和能由某个具体查询精确求解之间的距离。
