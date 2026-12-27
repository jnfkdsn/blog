---
title: 广播条件、Shape 约束与 witness
description: 推导一维广播的成功条件，追踪断言如何让后续运算可以依赖这一条件。
keywords: shape.cstr_broadcastable、shape.assuming、shape.witness、shape.is_broadcastable、广播、运行时断言
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import BroadcastCheck from './BroadcastCheck.vue'
</script>

# 广播条件、Shape 约束与 witness

上一节只要问一个输入的尺寸。现在有两个动态维 $m,n$，想把它们按广播规则配到同一维度上。即使已经各有一个 index 值，也还缺少一项判断。

[张量代数与计算语义](../../tensor-algebra/index.md)从输出坐标怎样选中输入解释广播。这里把单轴规则写全。两边等长就逐项对应。若一边只有一个元素，可以让这一边的下标恒为 0，另一边按原下标读取。多维时从右往左对齐，缺少的轴按长度 1 处理，每一轴都要满足条件。

$$
P(m,n)=(m=n)\lor(m=1)\lor(n=1).
$$

当 $P$ 成立时，若 $m=1$，输出大小取 $n$，否则取 $m$。特别地，0 和 1 得到 0，没有任何输出坐标需要读取。直接写成 $\max(m,n)$ 会在这里给出错误的 1。

<BroadcastCheck />

## 一项布尔判断和一项必须成立的约束

[单轴实验](../../../../../examples/mlir/scalar-compiler/dialect/inputs/pair.mlir)把两个非负整数分别装成只含一个尺寸的张量，调用 `shape.is_broadcastable`，把真假扩展成 1 或 0。输入 2 和 3 返回 0 完全正常。对照[转成普通整数运算后的判断](../../../../../examples/mlir/scalar-compiler/dialect/results/pair.mlir)和[16 对 CPU 结果](../../../../../examples/mlir/scalar-compiler/dialect/results/pairs.txt)，可以检验上面的公式。

若源操作要求输入必须能广播，后续的形状计算依赖这个前提，可以把依赖关系本身写进 IR。[另一个函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/broadcast.mlir)接收的 `%a`、`%b` 都是尺寸列表，`tensor<?xindex>` 里的问号表示列表长度未知。

```mlir
%w = shape.cstr_broadcastable %a, %b : tensor<?xindex>, tensor<?xindex>
%r = shape.assuming %w -> (tensor<?xindex>) {
  %s = shape.broadcast %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
  shape.assuming_yield %s : tensor<?xindex>
}
```

`%w` 是 `!shape.witness`。这里的约束要求广播条件成立。`shape.assuming` 让编译器知道，区域内的计算可以在满足这一前提后执行。它没有为失败形状准备另一个结果分支。若语言规定不满足时必须执行另一种算法，应当显式检验条件并转入相应路径。

## 证明的有效位置

用 `mlir-opt inputs/broadcast.mlir --convert-shape-constraints` 看[这一步的输出](../../../../../examples/mlir/scalar-compiler/dialect/results/checked.mlir)。里面出现了 `shape.const_witness true`。乍看之下，好像两张任意形状的张量都可以广播。接着往下读，`shape.is_broadcastable` 计算布尔值，`cf.assert` 检查它，然后才进入原来的区域。只有成功越过断言的执行才会到达这里。

所以常量 witness 的定义位置本身不能证明广播合法。若把依赖该前提的计算移到检查之前，或者移到一条绕过检查的路径上，仍需另外证明移动安全。这个转换例子到断言为止。上面的 CPU 表执行的是**可返回假的谓词**，没有拿失败输入去执行要求成功的断言。[Shape 操作定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Shape/IR/ShapeOps.td)分别说明了这两种语义。
