---
title: 整数集、分段边界与循环迭代域
description: 把带状矩阵的双层循环和方形域上的条件筛选写成同一组整数约束。
keywords: IntegerSet、affine_set、affine.if、affine.min、循环域、迭代空间、上下界
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Band from './Band.vue'
</script>

# 整数集、分段边界与循环迭代域

把 [`@band`](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/band.mlir) 的两个循环画到方格纸上。纵轴是外层的 i，横轴是内层的 j。设 $n\ge 0$，数组至少容纳 $n\times n$ 项。每个点代表一次写入，行尾的斜边会被数组右边界截断。

<Band />

## min 的两个结果对应两条约束

从外层得到 $0\le i<n$。内层循环要求

$$
i\le j<\min(i+3,n).
$$

要小于两数中的较小者，必须同时小于两者。又因为 j 是整数，$j<i+3$ 等价于 $j\le i+2$。把每条不等式的项移到左边，可以得到

$$
D_n=\{(i,j)\in\mathbb Z^2\mid
i\ge0,\quad j-i\ge0,\quad i+2-j\ge0,\quad n-1-j\ge0\}.
$$

外层的 $i<n$ 去哪里了？由 $i\le j$ 和 $j\le n-1$ 已经可以推出。反过来，任取满足这四条约束的点，第一条和刚推出的条件保证外层能走到 i，后三条保证内层会走到 j。两个循环步长都为 1，因此区间中间没有跳过的整数。

形式上的小变化会影响证明。如果 j 每次加 2，点还须满足 $j=i+2t$，其中 $t$ 为非负整数。只改动上、下界一般无法剔除那些隔一个出现的点。

## 从约束反过来生成循环

[同一文件的 `@filter`](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/band.mlir)先让两个循环都从 0 走到 n，再用 `affine.if` 筛选。条件就是上面的整数集。

```mlir
#inside = affine_set<(i, j)[n] :
    (i >= 0, j - i >= 0, i + 2 - j >= 0, n - 1 - j >= 0)>
// 在 n × n 个点上检查
affine.if #inside(%i, %j)[%n] {
  affine.store %x, %a[%i, %j] : memref<?x?xi32>
}
```

如果想省去条件判断，先固定 i，再把含 j 的约束分成两组。下界只有 i，上界是 $i+2$ 和 $n-1$。取最紧的上界，加 1 换回循环的开区间端点，便恢复了 `@band`。这个推导既解释代码怎么来，也说明为什么不能把 `min` 随意删掉。最后一行从 $n-1$ 开始，固定写三次会多写两项。

## 相同的写集合能推出什么

对于 $n\ge2$，带内点数为 $3(n-2)+2+1=3n-3$。当 $n=1$ 只有一个点，$n=0$ 时没有点。`@filter` 的条件却要检查 $n^2$ 次。这里比较的是源程序中的循环次数，编译器仍可以简化代码。

这两段程序还都按行递增、同一行按列递增，筛掉的迭代没有其他效果。若只知道它们产生同一个点集，就不知道先访问哪一个点，也不知道一个点是否被重复访问。下一段程序会在同一张表上交替读写。到那时，要比较的对象将从一个个点变成**有方向的点对**。
