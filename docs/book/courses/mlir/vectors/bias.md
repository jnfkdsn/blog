---
title: 把带列偏置的尾块变成固定形状的向量
description: 从第 50 章的双出口程序出发，解释两个读掩码、一次全宽加法和受限写入。
keywords: Linalg 向量化、tile、vector.mask、尾块、列偏置、掩码传送
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Bias from './Bias.vue'
</script>

# 把带列偏置的尾块变成固定形状的向量

回到本章开头的六项加法。C 有三行五列，偏置 b 有五项，计算 $Z_{ij}=C_{ij}+b_j$。右下角的块只应交付 $Z_{2,3}$ 和 $Z_{2,4}$。偏置只有一行，矩阵也只剩一行。能让两个读取共用同一个掩码吗？

## 分块确定上界，向量化确定值的形状

输入是[上章已经分块的程序](../../../../../examples/mlir/tensor-compiler/scheduling/results/tile.mlir)。其中 `linalg.generic` 每次只负责当前块，矩阵乘法还在循环外。对一个从 $(r,c)$ 开始的块，两个 `affine.min` 给出

$$
h=\min(2,M-r),\qquad w=\min(3,N-c).
$$

真实切片是 $h\times w$。因此同一段计算覆盖的迭代次数有上界，但具体是多少，可能要等到循环执行时才知道。

[调度的头两步](../../../../../examples/mlir/tensor-compiler/vectors/schedules/blocks.mlir)匹配这两个函数中的加法，明确给出向量大小。

```mlir
%map = transform.structured.match ops{["linalg.generic"]} in %root
    : (!transform.any_op) -> !transform.any_op
transform.structured.vectorize %map vector_sizes [2, 3] : !transform.any_op
```

这里的 2、3 对应加法的两个迭代轴。若一个操作还要遍历五列，单独指定三列向量也不能代替处理剩余两列的循环。外层的分块循环已经负责逐块推进。

## 两次读取为什么只需要九个掩码位

取 $C_{ij}=10i+j$，$b_j=100+j$。试着在四个块间切换。图中显示的是向量值，还没有给它们分配寄存器。

<Bias />

[生成的 IR](../../../../../examples/mlir/tensor-compiler/vectors/results/blocks.mlir)中，找到 `@both` 的最后一个循环巢，沿 `arith.addi` 向两侧看。

- 偏置映射只取列。`%9` 是 `vector<3xi1>`，条件为 $v<w$。`%10` 把这三个位置读成两行，映射是 `(d0) -> (0,d0)`。
- 矩阵映射取行、列。`%11` 是 `vector<2x3xi1>`，条件为 $u<h$ 且 $v<w$。`%12` 用它读 C。右下块的行条件只允许第 0 行。

这里的九位指 IR 中这两份逻辑掩码的元素数。单独看右下块，矩阵和偏置都只取两项。换到右上块，同样的两项偏置却要服务四个矩阵元素。掩码要按各自读取的对象推导。

右下块的切片只有一行两列，为什么 `%12` 里的 `vector.transfer_read` 仍标着 `in_bounds = [true, true]`？[向量化器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1405-L1416)先用 `%11` 屏蔽其余四个位置，实际启用的两个位置都在切片内。有了这层保证，才可以给内部传送标上这两个 `true`。以后[拆成逐行传送](./lowering.md#降秩后的行号检查)时，行号变成了固定下标，还得单独检查这一行是否存在。

## 未写出的计算也能影响结果吗

右下块中，C 的第二行读到三个 0，偏置的第二行却是 `[103,104,0]`。加法没有掩码，第二行真的能算出非零的数。它们为什么无害？

看 `%14` 的 `vector.transfer_write`。写回沿用矩阵掩码 `%11`，所以第二行没有位置被更新。对任意有效的 $(u,v)$，两个读条件都为真，加法给出的恰是 $C_{r+u,c+v}+b_{c+v}$。其他位置不写，块外的旧值由循环携带。再用[分块覆盖证明](../scheduling/tiles.md)，可得所有位置恰好被正确更新一次。M 或 N 为零时没有待处理的块。

这里依靠的是逐元素整数加法。某个无效位置即使产生了额外的数，也没有通路把它送入另一个有效位置。把下一步换成沿行轴求和，每个有效列只交一个数。第一列本应得到 126，若把第二行也加进来，就会得到 $126+103=229$。这一列本身有效，写掩码会把 229 原样交出去。要做归约，就得在合并之前分清哪些项有资格贡献。

## 顺着向量化器再看一次

[固定版的通用入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1357-L1427)按各个操作数的索引映射构造传送。对照[稍后整理过的程序](../../../../../examples/mlir/tensor-compiler/vectors/results/contract.mlir)，偏置读已经变成先取 `vector<3xi32>`，再做 `vector.broadcast`。变化的是广播放在哪一步。读哪些偏置元素、哪些 Z 可以写回，仍由同一套条件决定。
