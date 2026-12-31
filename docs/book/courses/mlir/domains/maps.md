---
title: 从 TOSA 广播生成 Linalg 索引映射
description: 逐项核对迭代范围、三张索引映射和标量区，再从输出块反推输入区域。
keywords: TosaToLinalg、Linalg、indexing_maps、迭代空间、标量区、分块
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

<script setup>
import BroadcastMap from './BroadcastMap.vue'
</script>

# 从 TOSA 广播生成 Linalg 索引映射

[三个加法](../../../../../examples/mlir/domains/broadcast.mlir)经过同一个 `tosa-to-linalg`。在[输出](../../../../../examples/mlir/domains/results/broadcast-linalg.mlir)里搜索 `tosa.add`，已经找不到这个名字。读 `bias` 会看到以下结构，变量改成了各自的用途。

```mlir
#id  = affine_map<(i,j) -> (i,j)>
#row = affine_map<(i,j) -> (0,j)>
// 函数体内
%dst = tensor.empty() : tensor<2x3xf32>
%sum = linalg.generic {
  indexing_maps = [#id, #row, #id],
  iterator_types = ["parallel", "parallel"]
} ins(%a, %b : tensor<2x3xf32>, tensor<1x3xf32>)
  outs(%dst : tensor<2x3xf32>) {
^bb0(%x: f32, %y: f32, %old: f32):
  %z = arith.addf %x, %y : f32
  linalg.yield %z : f32
} -> tensor<2x3xf32>
```

## 三张映射如何确定一次计算

先读第三张。目的张量有两行三列，映射为恒等，因而一次迭代 $(i,j)$ 就负责结果 $(i,j)$。六个合法坐标各有一次迭代。再读前两张。块参数 `%x` 收到 `A[i,j]`，`%y` 收到 `B[0,j]`。**映射的入参是迭代坐标**。这里能从结果坐标直接出发，靠的是第三张映射恰好为恒等。

`%old` 是这个目的位置提供的原值。标量区根本不读它，只交出一次 `arith.addf` 的结果。因此 `tensor.empty` 提供的未指定内容不会流入答案。若把 `%old` 也加进去，索引全对，编译依然错了。可以回看[归约初值](../structured/reduction.md)里第三个参数真正被用到的情况。

<BroadcastMap />

图中先选 `outer`，再沿着同一行逐格移动。左操作数只用一个元素，右操作数不断变化。换到下一行，右操作数的读取序列又从头开始。两轮读同一个元素没有冲突，这里读的是张量值。两轮也不会写同一结果坐标，因而两个轴都能标成 `parallel`。若后来让输入和输出复用一块可变内存，还要单独检查写入会不会覆盖将来需要的值。

## 一个足以覆盖全部坐标的检查

对任意迭代 $(i,j)$，用上一节的规则分别算出两个输入下标。输入轴长为 1 且结果轴更长时，在映射结果中填常量 0，其余轴沿用对应的迭代变量。两边都是 `1×3` 时，行变量唯一可能的值就是 0。数学上写 0 或写行变量等价，[转换器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L896-L905)在这种情况下保留行变量，[三张映射都是恒等](../../../../../examples/mlir/domains/results/graph.txt)。

这样构造的下标与原操作要求的下标逐轴相等，读到相同的两个数。标量区对它们执行原来的加法，第三张映射又一一覆盖整个结果。这就把逐点相等推广到了整张表。这里把同一浮点语义下的一次加法保留下来，没有交换多次加法的次序。

可以在[逐元素转换代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L873-L969)中找到这几项决定。确定目标形状、准备输入、构造访问映射和填充标量区，在这个实现里是可以分别追踪的工作。

## 分块计算需要读取输入的哪些位置 {#下一个算法只需要其中一部分信息}

假设下游要一次生成第 1、2 列的两行结果。迭代块为 $D=\{0,1\}\times\{1,2\}$。第二张映射 $f$ 决定 B 的需求集合

$$
f(D)=\{(0,1),(0,2)\}.
$$

四次加法只需两个不同的偏置值。若把块再按行切开，两个子块都需要这同一对值。由此可以研究跨块复用，实际是否只加载两次还取决于后面的存储和调度。

第 45–50 章的[需求区域分析](../scheduling/demand.md)由此获得了一项原先没有的能力。即使从未注册过 TOSA，它也能从 Linalg 映射看出某一行会被反复读取。代价是通用算法要求映射已经明确。若编译时还不知道 B 究竟有几行，究竟该写 `(0,j)` 还是 `(i,j)`？
