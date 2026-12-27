---
title: 单块 Region 的入口参数、捕获与返回
description: 为只执行一次的区域定义传值协议，从输入 5 追到结果 7。
keywords: Region、SingleBlock、IsolatedFromAbove、隐式捕获、my.scope、my.yield
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 单块 Region 的入口参数、捕获与返回

假如要把一段计算单独提出来，交给另一个工具检查，你希望在不读内部代码时就能列出它依赖哪些外部 SSA 值。把这段代码装进一个 Region，能直接得到这样的边界吗？

先看[第五章的选择](../representation/region-results.md)。`scf.if` 的条件写在操作数里，分支内的加法却可以直接使用外层定义的整数。只数 `scf.if` 的操作数，就会漏掉加法用到的值。我们打算定义一种更严格的作用域 `my.scope`。

## 一次执行，三处不同的名字

```mlir
func.func @once(%x: i32) -> i32 {
  %r = "my.scope"(%x) ({
  ^bb0(%v: i32):
    %two = arith.constant 2 : i32
    %sum = my.add %v, %two : i32
    my.yield %sum : i32
  }) : (i32) -> i32
  return %r : i32
}
```

先规定这个版本的行为。进入 `my.scope` 时，取它的第一个操作数，把值绑定到区域入口块的唯一参数，从第一条操作开始执行一次。若执行到 `my.yield`，取它的操作数作为 `my.scope` 的结果，继续执行作用域后面的程序。

外层调用 `@once(5)`。`%x` 在函数入口得到 5，`%v` 在进入区域时也得到 5。加法产生 7，`my.yield` 让外面的 `%r` 得到 7。`my.yield` 自己没有 SSA 结果。区域内的 `%sum` 也没有在函数的 `return` 处直接出现。外层能用的是父操作定义的 `%r`。

`%x` 和 `%v` 在这次执行中相等，在 IR 中却有各自的定义和使用链。查 `%x` 的直接使用者只会走到 `my.scope`，不会直接走到 `my.add`。想让一个已知的整数范围沿着这条路径往里传，分析还要知道这两个位置之间的对应。

## 把依赖放到入口上

把加法写成 `my.add %x, %two`，数值直觉几乎没有变化。可是，复制区域本身时，光给新入口参数找到实参已不够，还要设法安排它捕获的旧 `%x`。`IsolatedFromAbove` 禁止这种对上层 SSA 值的直接引用。[实验](../../../../../examples/mlir/scalar-compiler/dialect/results/rejected.txt)把这个引用单独改坏，得到了 `using value defined outside the region`。

隔离只管这一类引用。它没有承诺区域内部没有外部作用。例如 `func.call @outside(%v)` 可以通过符号找到另一个函数，且仍然只用自己的块参数。它也没有保证这段程序一定终止。

再看 [ScopeOp 定义](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)。`SingleBlock` 限制区域中的块数，`IsolatedFromAbove` 约束值从哪里取得。在同一副结构上，语言完全可以规定执行两次，第二次把上次结果当输入。没有哪一对括号能排除这种解释。还需要定义者说清执行次数和传值，并让实现和分析都守这份约定。
