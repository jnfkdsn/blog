---
title: 区域的控制流与副作用如何分别约束优化
description: 在同一个 scf.if 上改变已知条件和内存写入，区分可达性、结果无人使用和操作允许删除。
keywords: RegionBranchOpInterface、RecursiveMemoryEffects、SCCP、CSE、死代码删除
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Gate from './Gate.vue'
</script>

# 区域的控制流与副作用如何分别约束优化

`scf.if` 有两个区域。沿语法树走一次，两个都会遇到。实际执行一次，只进入其中一个。这个差别在看代码时很自然，写通用分析时却得找到一个不依赖名字 `if` 的办法把它告诉求解器。

## 从区域入口到第二个结果

给[上一节的函数](../../../../../examples/mlir/research/region.mlir)临时多加一个结果。开启时额外交出上限 99，关闭时额外交出下限 −4。这个标签只用来观察控制流。两个常量在分支外定义，和样本的值无关。

```mlir
%y:2 = scf.if %enabled -> (tensor<7xi32>, i32) {
  …
  scf.yield %z, %hi : tensor<7xi32>, i32
} else {
  scf.yield %x, %lo : tensor<7xi32>, i32
}
return %y#0, %y#1 : tensor<7xi32>, i32
```

`RegionBranchOpInterface` 让分析器分两次询问。站在父操作的入口，给定已知的操作数，哪些区域可能执行？站到某个区域的出口，接下来会去哪里，又会定义哪些值？[IfOp 的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/IR/SCF.cpp)中可以分别查 `getEntrySuccessorRegions` 和 `getSuccessorRegions`。后者在两个分支结束时都指向父操作的结果。再看终结操作交出的值，第二个操作数才对应标签。

于是控制信息限制了合流的输入。把常量传播在标签上算一遍，得到

| 开关在编译时的值 | 第二个结果的可达来源 | `--sccp` 后返回的标签 |
|---|---|---|
| [未知](../../../../../examples/mlir/research/results/dynamic.mlir) | 99 和 −4 | `%0#1` |
| [假](../../../../../examples/mlir/research/results/false.mlir) | −4 | `%c-4_i32` |
| [真](../../../../../examples/mlir/research/results/true.mlir) | 99 | `%c99_i32` |

打开假分支记录，还能看见真分支的限幅。这个 Pass 已经把 `return` 中的第二个值替换成常量。只统计还剩几个区域，就会错过这次优化。[第 19 章的 my.scope](../dialect/region-edges.md)还有另一种去向，控制可以直接回到父操作，跳过唯一的区域。按区域个数猜边，在那里连可能的来源都列不全。

现在可以回答[开头的比较](./representation.md)。标签只说明控制走了哪条路径。开关确定为真时，每一项都经过限幅，故 $Y_i\le 99$。若开关未知，取开关为假、$X_i=120$，就能推翻 $Y_i<100$。若输入另有保证 $X_i\le B$，则两条路径合起来可以报告 $\max(99,B)$。只要 $B<100$，无需知道开关也能消掉比较。

这段推理还要用到逐项函数的语义。上表中的 SCCP 实验只观察了标签。第 67、68 章将开启分支里的一项取出来，单独研究它的上界。

## 结果无人使用，为什么还要保留条件分支

撤掉标签，恢复运行时开关。现在调用者决定直接返回输入 `%x`。原来的 `%y` 没有任何使用者。再给程序做一个很小的修改，在进入真分支时写一次标志。

```mlir
memref.store %hi, %flag[] : memref<i32>
```

<Gate />

[只改返回值](../../../../../examples/mlir/research/results/unused.mlir)，`--cse` 后函数里只剩返回。[加上写入](../../../../../examples/mlir/research/results/effect.mlir)，条件和写入都保留了。若标志原来是 0，调用者可以在返回后读取它，分辨真分支是否执行过。操作结果的使用链上找不到这一位观察者。

[通用 CSE](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp) 处理重复计算时也会检查 `isOpTriviallyDead`。[IfOp 的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)带有 `RecursiveMemoryEffects`，允许检查深入内部操作。真分支里出现写入，对仍有可能进入这个分支的调用，直接丢掉外层操作便缺少依据。遇到一个没有提供效果信息的陌生操作，也不能靠“暂时没发现写入”放行。

还有一个细节。第二份记录连限幅也保留了。语义上只写标志便足够，这趟删除检查却没有替 `scf.if` 重建一个不返回张量的签名，`scf.yield` 仍在用限幅结果。**发现外层效果必须保留，与找到内部最小的必要计算，是不同深度的变换。**
