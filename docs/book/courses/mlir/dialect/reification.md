---
title: 形状具体化与 tensor.dim 的前移
description: 用输入维度表达输出形状，让只求行数的函数避开整张矩阵的计算。
keywords: ReifyRankedShapedTypeOpInterface、reifyResultShapes、OpFoldResult、tensor.dim、形状具体化、形状物化
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import DimQuery from './DimQuery.vue'
</script>

# 形状具体化与 tensor.dim 的前移

有一个函数先算完整张结果矩阵，最后只把它的行数交给调用者。

```mlir
func.func @rows(%x: tensor<?x4xf32>) -> index {
  %y = my.add_one %x : tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %m = tensor.dim %y, %c0 : tensor<?x4xf32>
  return %m : index
}
```

`%m` 的定义依赖 `%y`。如果编译器只懂得沿 SSA 使用关系删除没用的计算，`my.add_one` 显然还不能删。我们希望先构造一个只依赖 `%x` 的行数表达式，让 `%y` 失去这个使用者。

## 把尺寸关系交给构造器

形状具体化（reification）把“第几维和谁相等”写成调用方能直接使用的属性或 SSA 值。`ReifyRankedShapedTypeOpInterface` 的 `reifyResultShapes` 接收一个构造器和存放答案的列表。外层按结果排列，内层按这个结果的维度排列。一个结果两维，就有一行两个位置。

[实现](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)逐维查看输入类型。已知大小时返回 index 属性，动态时在调用者指定的位置建立一次 `tensor.dim`。两种答案都放进 `OpFoldResult`。它可以装 `Attribute` 或 `Value`，使用者不必为了一个已知的 4 先插入一条常量指令。

<DimQuery />

`@rows` 的答案是 `[[dim(%x, 0), 4]]`。如果对 `%y` 做一次 `tensor.dim` 再交回来，表达式在数学上当然没错，却仍依赖将要删掉的计算。这里特意要求在 `my.add_one` 之前构造。操作数 `%x` 已经可用，新结果 `%y` 还不可用。

## 从查询到改写再到删除

[Shapes Pass](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)先收集目标操作，再分别处理，避免遍历时顺手删掉下一条将要访问的查询。它只替换维号已知且在界内的 `tensor.dim`。若拿到已构造的值，就把使用接过去。若拿到属性而当前位置需要 SSA 值，就在这里构造 `arith.constant`。

对照[具体化后](../../../../../examples/mlir/scalar-compiler/dialect/results/dimensions.mlir)和[再做规范化后](../../../../../examples/mlir/scalar-compiler/dialect/results/forwarded.mlir)的最后一个函数。前者的 `return` 已改用查询输入所得的行数，但 `my.add_one` 仍在。后者只剩常量、`tensor.dim %arg0` 和返回。这里真正利用了两个事实，形状保持使新查询正确，原计算无可观察效果且结果已无人使用使删除成立。

再回头看同一记录里的 `@shape0`。它把矩阵本身返回，规范化删掉的是为了展示形状而额外生成的无用查询。一个接口负责给出计算尺寸的办法，是否值得构造、哪些位置要用，仍由调用它的算法决定。

## 串两次加一，查询能移多远

把 `@rows` 中的一层改成[连续两层](../../../../../examples/mlir/scalar-compiler/dialect/inputs/chain.mlir)。从输入 `%x` 计算 `%a`，再从 `%a` 计算 `%b`，最后查询 `%b` 的行数。两层都保持形状，数学上一次就能写出答案。现在的 Pass 能做到吗？

先按[第十二章的分步观察方法](../rewriting/attribution.md)拆开命令。前两条命令只运行形状具体化，后两条每次还加上规范化。第二遍总是接着本组第一遍的输出运行。

```sh
opt=../runs/dialect/course-opt
"$opt" inputs/chain.mlir --my-shapes > raw.mlir
"$opt" raw.mlir --my-shapes
"$opt" inputs/chain.mlir --my-shapes --canonicalize > clean.mlir
"$opt" clean.mlir --my-shapes --canonicalize
```

先从 `return` 倒着找它实际使用的 `tensor.dim`，再数整个函数里还剩几条操作。下表沿用原程序的名字，`%a` 表示第一层的结果。

| 处理到哪里 | 返回的行数取自 | 加一条数 | `tensor.dim` 条数 |
| --- | --- | --- | --- |
| 输入 | `%b` | 2 | 1 |
| 只具体化 [一遍](../../../../../examples/mlir/scalar-compiler/dialect/results/chain-raw-1.mlir) | `%a` | 2 | 2 |
| 只具体化 [两遍](../../../../../examples/mlir/scalar-compiler/dialect/results/chain-raw-2.mlir) | `%x` | 2 | 3 |
| 具体化并规范化 [一遍](../../../../../examples/mlir/scalar-compiler/dialect/results/chain-1.mlir) | `%a` | 1 | 1 |
| 具体化并规范化 [两遍](../../../../../examples/mlir/scalar-compiler/dialect/results/chain-2.mlir) | `%x` | 0 | 1 |

第一遍先处理 `%a`，构造 `dim(%x,0)`。此时还没有人问 `%a` 的行数，这个答案暂时无人使用。接着处理 `%b`，构造 `dim(%a,0)`，把原查询的使用者 `return` 接到这里，删除被替换的 `dim(%b,0)`。至此，`%a` 上终于有了可以改写的查询，可是这一遍已经访问过它了。

只做具体化的第二遍又为 `%a` 生成一次 `dim(%x,0)`，这回它接管了返回值。处理 `%b` 时又产生一条无人使用的 `dim(%a,0)`。于是总共三条查询，只有一条通向返回值。这个 Pass 会为每个加一构造尺寸表达式，既不复用上一遍的答案，也不负责清理失去使用者的加一。

还要核对 `tensor.dim` 的第二个操作数。即使张量来源完全正确，把维号从 0 改成 1，函数也会通过验证。对一张三行四列的矩阵，它将返回 4。随书检查从 `return` 找到实际供值的查询，既追踪张量的定义，也确认维号来自 `arith.constant 0 : index`。

每遍末尾再运行 `--canonicalize`，才会在这里清掉多余的查询和无用的纯计算。**查询前移了几层**和**删掉了几层计算**是两个可以分别观察的结果。

在这条直线上，若从最后一个使用向定义倒着处理，后一步正好能接住前一步生成的新查询。更一般的图上需要安排哪些位置重新匹配，就又回到了[第十三章的工作表](../rewriting/worklist.md)。接口解决了一次怎样改，驱动决定改写机会能传多远。
