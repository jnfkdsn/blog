---
title: 从 linalg.generic 读出一次结构化计算
description: 把迭代点、输入坐标、输出坐标和标量块参数对应起来，辨认广播与转置。
keywords: Linalg、结构化算子、linalg.generic、indexing_maps、索引映射、iterator_types、广播、转置、linalg.yield
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import MapGrid from './MapGrid.vue'
</script>

# 从 linalg.generic 读出一次结构化计算

有一个三元素向量 $V=[4,7,9]$。要让两行都等于 V，写成循环只需要一条赋值。

```python
for i in range(2):
    for j in range(3):
        y[i, j] = v[j]
```

在赋值两边，左侧用到 $i,j$，右侧只用到 $j$。**广播的全部重复关系已经写在下标里。** Linalg 的通用结构化操作 `linalg.generic` 把这些下标单独列出来。先看[`@stamp`](../../../../../examples/mlir/tensor-compiler/structured/inputs/maps.mlir)，它的标量计算简单到只传回一个值。

```mlir
#col = affine_map<(i,j) -> (j)>
#id  = affine_map<(i,j) -> (i,j)>

%r = linalg.generic {
    indexing_maps = [#col, #id],
    iterator_types = ["parallel", "parallel"]
  } ins(%v : tensor<3xi32>) outs(%dst : tensor<2x3xi32>) {
  ^bb0(%x: i32, %old: i32):
    linalg.yield %x : i32
  } -> tensor<2x3xi32>
```

## 从迭代点到标量形参

`iterator_types` 有两项，因而一个迭代点由两个数指定。给它取名 $(i,j)$。这两个名字出现在每条映射的左边，它们的顺序和两个迭代器一致。`parallel` 声明相应维度上的迭代可以并行，当前写法没有指定线程或启动方式。

`indexing_maps` 与操作数按顺序配对，先是 `ins`，然后是 `outs`。从迭代点 $(1,1)$ 出发，分别代入两条映射。

| 操作数 | 索引映射 | 对应元素 | 区域中的参数 |
|---|---|---|---|
| `%v` | $(i,j)\mapsto(j)$ | $V[1]=7$ | `%x` |
| `%dst` | $(i,j)\mapsto(i,j)$ | 目标的第 1 行第 1 列 | `%old` |

所以 `%x` 是取出的元素 7。区域里的 `%x` 和 `%old` 都是 `i32` 标量。`linalg.yield %x` 交出这次计算的标量，外层按第二条映射决定结果位置，得到 $R[1,1]=7$。操作自身的 SSA 结果 `%r` 才是两行三列的完整张量。

图中每个按钮代表一次迭代。先在广播中选 $(0,1)$ 和 $(1,1)$。再切到转置，对照同一个迭代点在输入表和输出表里的位置。

<MapGrid />

## 一条坐标被省略，意味着谁在共享

对固定的 $j$，两个迭代点在 V 上读同一格，在 R 上写不同格。这样既解释了为什么会产生两行相同的数，也解释了为什么每个结果位置只有一次写入。`%old` 没有用途，给 `%dst` 换一份同形状、不同内容的张量，结果完全一样。

若改成读 $X[i,j]$、向 $(j,i)$ 交付，得到

$$
R[j,i]=X[i,j].
$$

[`@transpose`](../../../../../examples/mlir/tensor-compiler/structured/inputs/maps.mlir)表达的正是这个式子。迭代点仍然排成两行三列，结果却是三行两列。把第一个迭代器简单称为“输出的行循环”就会读反。这也给了我们阅读陌生 Linalg 操作的一个起点，先为迭代坐标单独命名，再沿每张表的映射推导它扮演的角色。

到目前为止，用来计算的格子有六个，循环边界却没有直接写进 `linalg.generic`。尤其是广播，向量 V 只能告诉编译器有三列。两行从哪里来？
