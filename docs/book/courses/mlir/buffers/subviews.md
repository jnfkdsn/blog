---
title: 嵌套 subview 与 reinterpret_cast 的坐标基准
description: 推导子视图的偏移与步长合成，核对相同参数在两条操作上的不同结果。
keywords: memref.subview、memref.reinterpret_cast、降阶、相对偏移、视图合成
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import ViewBase from './ViewBase.vue'
</script>

# 嵌套 subview 与 reinterpret_cast 的坐标基准

一条长度 32 的数组，第 $j$ 格恰好存着 $j$。先从第 2 格开始，隔一格取一格，共取 12 项。随后再给三个数字，起点 1、长度 4、步长 3。结果的第一项会是 1 还是 4？

下面两条操作都接收刚才选出的 12 项。它们对“起点 1”的解释不同。

## subview 把新坐标代入父视图

[`@views`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/views.mlir) 的第一步给出 U。

```mlir
%u = memref.subview %x[2] [12] [2]
  : memref<32xi32> to memref<12xi32, strided<[2], offset: 2>>
```

U 的第 $q$ 格对应原表的 $2+2q$。第二次 `subview` 选择 U 的 $1,4,7,10$ 四个位置。

```mlir
%v = memref.subview %u[1] [4] [3]
  : memref<12xi32, strided<[2], offset: 2>>
    to memref<4xi32, strided<[6], offset: 4>>
```

把 $q=1+3p$ 代回 U 的公式，得到 $2+2(1+3p)=4+6p$。所以 V 的偏移为 4，步长为 6。最后一项取 U 的位置 10，在长度 12 以内。

对同阶的多维子视图，第 $k$ 条轴都做一次 $i_k=a_k+t_kp_k$ 的代换。将常数项与含 $p_k$ 的项分开，

$$
o'=o+\sum_k a_ks_k,\qquad s'_k=t_ks_k .
$$

长度由本次选择的项数给出。若某条长度为 1 的轴在结果中被省去，它的坐标固定为 0。该轴的起点仍会贡献偏移，省掉的是结果中不再需要变化的那条坐标。

## reinterpret_cast 重新给出相对于数据指针的布局

```mlir
%r = memref.reinterpret_cast %u to offset: [1], sizes: [4], strides: [3]
  : memref<12xi32, strided<[2], offset: 2>>
    to memref<4xi32, strided<[3], offset: 1>>
```

[这条操作](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td#L1336-L1418)保留底层两根指针，直接采用给出的偏移、尺寸和步长。这次对 $p$ 使用的是 $1+3p$。U 的偏移和步长都没有再乘进去。原数组的第 1 格并不在 U 选中的 12 格里，在本例的整块分配中却仍是有效位置。

<ViewBase />

[实际调用](../../../../../examples/mlir/tensor-compiler/buffers/results/positions.txt)返回四对值。第二对 `(10,4)` 意味着两个视图在同一逻辑坐标 1 上访问了不同位置。换一个问题，V 的位置 0 和 R 的位置 1 却都访问第 4 格。要判断能不能一边写一边读，逐个比较相同下标显然不够。[下一节](./overlap.md)会使用这一点。
