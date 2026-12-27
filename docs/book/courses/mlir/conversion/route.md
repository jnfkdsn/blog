---
title: 二元组跨调用与汇合块的分量次序
description: 把一个额外标签放在二元组之后，从调用实参追到两条边和三个返回值。
keywords: func.call、flattenValues、slice、返回列表、分量顺序、cf.br
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import PairPath from './PairPath.vue'
</script>

# 二元组跨调用与汇合块的分量次序

[`@probe`](../../../../../examples/mlir/scalar-compiler/conversion/inputs/pair.mlir) 先把 `x` 和常数 22 打包，再把条件、包和标签 5 一起交给 `@route`。函数返回一个可能改变了的包和原来的标签。标签单独占一个位置，正好用来检查拆包后有没有多取一项。

```mlir
%q, %t = func.call @route(%c, %p, %tag)
  : (i1, tuple<i32, i32>, i32) -> (tuple<i32, i32>, i32)
```

## 进入函数时拼接，回到调用者时切分

实参有三组，宽度是 1、2、1。新的调用传四个值。返回只有两组，宽度是 2、1。新的调用产生三个值。[实际打印](../../../../../examples/mlir/scalar-compiler/conversion/results/normal.mlir)把它们写成 `%0:3`，按 `%0#0`、`%0#1`、`%0#2` 引用。

<PairPath />

在 [CallOpSignatureConversion](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Func/Transforms/FuncConversions.cpp#L27-L65) 里，每转换完一个旧结果，就拿结果类型列表的新长度减旧长度。第一次 $2-0=2$，第二次 $3-2=1$。造好新调用后，从偏移 0 开始按记录的宽度取 `slice`，于是得到

```text
%q  ↦  [%0#0, %0#1]
%t  ↦  [%0#2]
```

这解释了源码中为何先计算宽度，稍后才做替换。新调用需要一份平的结果类型列表，旧结果的用户却需要分组。`%q` 的两个投影各取一项，原来直接读取 `%t` 的调用必须跳过前两项。

## 两条路径使用同一套返回约定

打开 `@route`。条件为真，左边传入原包和标签。条件为假，右边在本地另造 `(7,3)`。两条边来到同一个 `^out`。把转换结果中的名字换回各自的含义，得到下面几行。

```mlir
^left:
  cf.br ^out(%x, %y, %tag : i32, i32, i32)
^right:
  cf.br ^out(%seven, %three, %tag : i32, i32, i32)
^out(%a: i32, %b: i32, %t: i32):
  return %a, %b, %t : i32, i32, i32
```

这里没有在运行时打包再拆包。`Jump` 按组拼接边上的值，目标块照相同顺序接收，`return` 仍按这个顺序交出。编译时建立的映射使每条路径都能保持原来二元组和标签的区别。

检验时还应反过来读。若看到加法用 `#0` 和 `#1`、外部记录用了 `#2`，只能说明调用之后的使用位置符合预期。到底哪个分量进了第一个位置，要继续向前追两条入边，直到各自的生产者。
