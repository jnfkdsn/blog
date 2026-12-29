---
title: 单行与双行微内核如何共享 B 的向量
description: 沿输出列做向量化，在两个循环层次传递部分和，算出并排更新两行能省下的读取。
keywords: 微内核、microkernel、向量化、行分块、scf.for、iter_args、寄存器分块
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

<script setup>
import PanelUse from './PanelUse.vue'
</script>

# 单行与双行微内核如何共享 B 的向量

固定 $k=2$。一次迭代要把这八个乘积加进输出。

$$
\begin{bmatrix}3\\0\end{bmatrix}
\begin{bmatrix}2&-2&3&1\end{bmatrix}
=
\begin{bmatrix}6&-6&9&3\\0&0&0&0\end{bmatrix}.
$$

左边是一列乘一行，叫作外积。这里第二行恰好全零。编译时还不知道 $A_{12}$ 的值，所以仍为第二行生成了乘法。两行所需的右操作数完全相同。

## 四个分量沿哪一维展开

把同一行四列的部分和放进 `vector<4xf32>`。一次更新需要 $A$ 的一个标量和 $B$ 的一整行。[`step`](../../../../../examples/mlir/kernels/panel.mlir)将标量广播到四个位置。

```mlir
%f = memref.load %a[%i, %k] : memref<2x?xf32>
%s = vector.splat %f : vector<4xf32>
%prod = arith.mulf %s, %row : vector<4xf32>
%new = arith.addf %acc, %prod : vector<4xf32>
```

第 $j$ 个分量恰好执行上一节 $s_{ij}(k)$ 的一步。四个分量拥有不同的输出列，任意两项之间都不用求和。这是本次沿列展开能保持每个位置舍入次序的理由。[沿归约维展开](../vectors/products.md)则还要决定如何合并部分积。

## 同一行 B 读一次还是两次

把输出的一小块留在累加器里，沿 $K$ 更新完再写回，这段内层计算常称为微内核。我们在[同一文件](../../../../../examples/mlir/kernels/panel.mlir)里写了两种安排。`single` 把一行 $C$ 更新完，再处理另一行。`pair` 让两行同时处于更新中，读一次 `%row`，传给两次 `step`。

<PanelUse />

对于 $K$ 个位置，两种安排都是 $2K$ 次标量加载、$2K$ 次向量乘法、$2K$ 次向量加法，加载与写回 $C$ 各两条向量操作。变化的是对 $B$ 的向量读取，单行 $2K$ 次，双行 $K$ 次。代价是处理第二行时第一行的累加器必须继续保留。推广到 $h$ 行时，同一个右操作数最多供 $h$ 行共享，同时有 $h$ 个累加向量活跃。寄存器放不下时，额外的保存和恢复可能抵消收益。

## 两层 scf.for 如何传递同一对向量

在 `pair` 中找三处名字。为看清值的去向，下面省略类型、边界计算和 `step` 调用。

```mlir
%out:2 = scf.for %base = %z to %len step %two
    iter_args(%p = %l, %q = %h) ... {
  %part:2 = scf.for %k = %base to %end step %o
      iter_args(%x = %p, %y = %q) ... {
    // %u, %v 分别从 %x, %y 更新
    scf.yield %u, %v ...
  }
  scf.yield %part#0, %part#1 ...
}
```

`%l` 和 `%h` 只负责外层的第一次进入。到 $b=2$ 时，`%p` 的第零个分量已经是 6，`%x` 从它开始。内层的 `yield` 先把 12 传到 $k=3$，然后产生 11。外层的 `yield` 把 11 交给起点为 4 的余块。若误写成 `%x = %l`，两个名字的类型仍相同，第二块收到的却是 7。

两个微内核都是显式编写的实现。要看从结构化程序请求自动分块的做法，可对读[第 49 章的调度](../scheduling/language.md)。这里特意把两层状态写出来，下一步可以直接查机器上的累加器是否照此传递。
