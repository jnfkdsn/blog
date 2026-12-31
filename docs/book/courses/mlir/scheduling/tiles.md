---
title: 串行分块中的局部计算与结果回写
description: 沿两层 scf.for 追踪四个块，证明循环携带的整张量最终覆盖每一项输出。
keywords: tiling、scf.for、iter_args、affine.min、tensor.insert_slice、结果组装
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Assembly from './Assembly.vue'
</script>

# 串行分块中的局部计算与结果回写

先打开一份[实际生成的程序](../../../../../examples/mlir/tensor-compiler/scheduling/results/product.mlir)。从返回值向前读，见到的第一个生产者是一条 `scf.for`。循环里面有矩阵乘法，循环外面还有一条 `linalg.fill`。这三者各自负责哪一部分结果？

为让坐标容易辨认，这次把[输入](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir)固定为上章的 $3\times4$ 和 $4\times5$ 矩阵，把初值矩阵改为全 5，最后一步改成每项乘 2。也就是

$$
Y_{ij}=2\left(5+\sum_{k=0}^3 A_{ik}B_{kj}\right).
$$

[现成的调度](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/product.mlir)先分块最后一步，再把乘法移到块内。第 49 章再打开这份调度。现在只看结果。

## 同形的初值张量和分块结果如何分工 {#同样形状的两张表}

[原程序](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir)用两个 `tensor.empty`，一个给 `fill` 作目的，另一个用来组装 Y。经过公共子表达式消除，[分块后的 IR](../../../../../examples/mlir/tensor-compiler/scheduling/results/product.mlir)里只剩一个 `%0`，这两处都用它。

注意 `fill` 产生了一个新值 `%1`。局部矩阵乘法从 `%1` 取初值，15 项全为 5。外层循环从 `%0` 开始组装 Y，它的初始内容仍未指定。每块乘二只读乘法结果，因而不依赖这些未指定的内容。

共用一个 SSA 值能省下一份实际存储吗？看[这次缓冲化的结果](../../../../../examples/mlir/tensor-compiler/scheduling/results/product-buf.mlir)，循环外的两条 `memref.alloc` 各分配一张 `3×5` 的表。`fill` 把 5 写入 `%alloc_0`，循环用 `%alloc` 组装 Y。

内层循环里还有一条 `memref.alloc`，为当前块分配局部累加器 `%alloc_5`。四个块各执行一次，所以这份程序有三处分配语句，一次调用累计分配 $2+4=6$ 次。

沿两层循环取出骨架，把数字名改成角色名，省去类型。

```mlir
%Y = scf.for %r = %c0 to %c3 step %c2 iter_args(%rows = %empty) {
  %rowGroup = scf.for %c = %c0 to %c5 step %c3 iter_args(%acc = %rows) {
    // 产生 %patch，形状为 h × w
    %next = tensor.insert_slice %patch into %acc[%r,%c] [%h,%w] [1,1]
    scf.yield %next
  }
  scf.yield %rowGroup
}
```

内层每轮交给下一轮的是一张 `3×5` 的表。假如只交出局部块，处理右侧时就失去了左侧结果。外层每轮同样要交还整张表，下一组行才能保留之前已经写好的部分。

<Assembly />

## 右下角余块的实际高度与宽度 {#右下角这一轮}

两个 `affine.min` 分别取 $h=\min(3-r,2)$ 和 $w=\min(5-c,3)$。在 $(r,c)=(2,3)$ 处，h 为 1，w 为 2。沿着[内层的四个切片](../../../../../examples/mlir/tensor-compiler/scheduling/results/product.mlir)读一遍。

1. 从 A 的 $(2,0)$ 取 $1\times4$，从 B 的 $(0,3)$ 取 $4\times2$。
2. 从全 5 的表中取 $1\times2$。它是局部乘法的 `outs`，参与累加。
3. 再从当前结果表取相同坐标的 $1\times2$，交给局部乘二的 `outs`。检查区域体，乘二用的是 `%in`，另一个参数 `%out` 根本没有被读取。

程序中切片的静态类型留着问号，因为同一个循环体还要处理第一块。每轮真正使用的长度由 h、w 决定。

## 从局部值相等到整张量相等

在一次内层迭代开始时，规定已经访问过的每个块都等于原公式在那里的值。尚未访问的区域不作任何承诺。最开始这个条件自然成立。由[局部坐标代换](./contraction.md)，这一轮产生的补丁恰好等于相应区域的答案。`insert_slice` 只改变补丁覆盖的位置，其余位置保留，于是下一轮仍满足条件。

还差一步。任取合法位置 $(i,j)$，能覆盖它的起点只能是 $(2\lfloor i/2\rfloor,3\lfloor j/3\rfloor)$。循环确实访问这个起点，截短的尾块仍覆盖它。故最终没有未指定的格子，`return` 交出的就是完整 Y。

这里证明的是张量值的构造。循环携带整张表没有指明是否复制整张表。[第 50 章](./costs.md)会到缓冲化后的程序中找实际复制的位置。
