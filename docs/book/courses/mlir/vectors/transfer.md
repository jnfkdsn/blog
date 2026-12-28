---
title: 向量传送的起点、置换与广播
description: 从 transfer_read 的结果坐标反推来源，分清固定一行、换轴和重复取值。
keywords: vector.transfer_read、vector.transfer_write、permutation_map、降秩、广播、minor identity
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Window from './Window.vue'
</script>

# 向量传送的起点、置换与广播

给一张三行五列的表 A 编号，$A[i,j]=10i+j$。希望从 $(2,3)$ 开始读两行三列。第一行能取到 23、24，接下去就到矩阵外了。[实验中的第一条读](../../../../../examples/mlir/tensor-compiler/vectors/inputs/window.mlir)仍然给出形状完整的向量。

```mlir
%pad = arith.constant -1 : i32
%v = vector.transfer_read %a[%c2, %c3], %pad
     : memref<3x5xi32>, vector<2x3xi32>
```

`%c2` 和 `%c3` 分别代表 2 和 3。`%v` 的两行是 `[23,24,-1]` 和 `[-1,-1,-1]`。越过右边界的那一项也没有接着去读下一行。边界按逻辑坐标判断，不能把整个分配当作一条足够长的线。

## 从向量坐标反推矩阵坐标

[`vector.transfer_read`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L1277-L1320) 有三部分信息。起点按来源的秩给全，向量类型决定要填写多少个位置，`permutation_map` 说明向量各轴沿来源的哪一轴移动。

上面的映射省略了。这个例子里默认是 `(i,j) -> (i,j)`。向量的 $(u,v)$ 对应 $A[2+u,3+v]$。下面的图可以移动起点，或换一种读法。先移到 $(1,1)$，让每个位置都有来源。

<Window />

映射写作从来源轴到向量轴的投影与置换。读某一项时可以反过来用它。**从起点的副本开始，依次看箭头右边的各项。若第 k 项写的是来源轴 d，就把向量的第 k 个下标加到 d 上。** 没有出现的来源轴保持起点不动。

| 映射 | 向量形状 | 起点为 $(r,c)$ 时的来源 |
|---|---|---|
| `(i,j) -> (i,j)` | 2×3 | $A[r+u,c+v]$ |
| `(i,j) -> (j,i)` | 3×2 | $A[r+v,c+u]$ |
| `(i,j) -> (j)` | 3 | $A[r,c+u]$ |
| `(i,j) -> (0,j)` | 2×3 | $A[r,c+v]$ |

最后一行的 0 是广播。向量第一个下标变化时，来源坐标保持不动。它不会把来源行号清零。起点若在第 2 行，两行都从第 2 行读。

第三行只读一行，仍然要传两个起点下标。这就是传送中的降秩。默认映射在向量秩较小时选择来源最靠后的那些轴，常称为 *minor identity*。可以在[改写后的 IR](../../../../../examples/mlir/tensor-compiler/vectors/results/transfer.mlir)里找出没有显式写映射的三项读取。

## 坐标确定之后才轮到地址

若 A 是[第 38 章的跨步视图](../buffers/address.md)，元素步长为 $(s_0,s_1)$，偏移为 o。用第二行的置换读，地址中的元素编号为

$$
o+(r+v)s_0+(c+u)s_1.
$$

向量内相邻的两个末轴元素相距 $s_0$，行主序下通常跨过一整行。编译器可以先按地址方便的方向读，再转置。它必须保留这张对应表，不能因为结果是向量便认定访存连续。

## 写回为什么不能照搬广播

[`vector.transfer_write`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L1533-L1563) 也从起点和映射确定每一项的去处。若允许把 `(0,j)` 用于写入，向量两行的同一列就会写向同一位置，而它们可能是不同的数。这个操作没有给出冲突时选择哪一行的规则，因此不允许这样的广播写。

在[同一个实验](../../../../../examples/mlir/tensor-compiler/vectors/results/windows.txt)里，把前面读到的六个数各加 1，再从 $(2,3)$ 起写入另一张三行五列的表。填充值也参与了加法，得到四个 0。检查 `patch`，只有最后两格从 −99 改成了 24、25。越界读有替代值，越界写则没有对应的目标位置。
