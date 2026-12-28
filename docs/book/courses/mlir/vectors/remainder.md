---
title: 向量主循环与标量余块的覆盖证明
description: 比较每块带掩码和分离余块两种实现，分别检查读写范围、零长度和末次迭代。
keywords: 标量余块、尾部处理、向量化、vector.load、vector.store、越界访问
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Tail from './Tail.vue'
</script>

# 向量主循环与标量余块的覆盖证明

假如大多数块都完整，能不能把边界处理从主循环中取出去？把问题缩到一行，计算

$$
y_i=2(x_i+1),\quad 0\le i<N.
$$

[输入程序](../../../../../examples/mlir/tensor-compiler/vectors/inputs/map.mlir)用两个等长、连续、不重叠的 f32 缓冲区。两步浮点运算依次执行。N 非负，地址和循环算术都可表示。后面的机器代码和计时实验将用同一接口。

## 每四项做一次带掩码的计算

[第一份调度](../../../../../examples/mlir/tensor-compiler/vectors/schedules/line.mlir)用 4 分块，再向量化每一块。[结果](../../../../../examples/mlir/tensor-compiler/vectors/results/masked.mlir)以 $b=0,4,8,\ldots$ 为块起点，且只在 $b<N$ 时执行。令 $w=\min(4,N-b)$。向量的第 t 项有效当且仅当 $0\le t<w$。

图中每格表示一个逻辑元素。试试长度 3、4、5 和 11。把最后的填充值也经过一遍加法和乘法，再确定哪些结果能留在输出里。

<Tail />

最后一次的无效位置读取 0，计算得到 2，写掩码阻止这些 2 离开向量。若只屏蔽写，读操作本身仍须满足范围约定。若只屏蔽读，完整的写就可能改变输出范围以外的内容。

## 先算出只有完整块的一段

[第二份实现](../../../../../examples/mlir/tensor-compiler/vectors/inputs/split.mlir)由我们手写，令

$$
q=\lfloor N/4\rfloor,\qquad r=N\bmod4,\qquad E=N-r=4q.
$$

```mlir
%rest = arith.remui %n, %c4 : index
%end = arith.subi %n, %rest : index
scf.for %i = %c0 to %end step %c4 {
  %v = vector.load %x[%i] : memref<?xf32>, vector<4xf32>
  %a = arith.addf %v, %ones : vector<4xf32>
  %b = arith.mulf %a, %twos : vector<4xf32>
  vector.store %b, %y[%i] : memref<?xf32>, vector<4xf32>
}
```

这一段把每次四项都能读写的责任放在循环边界上。若某次迭代开始于 $4k<E$，则 $k\le q-1$，最大下标 $4k+3\le E-1<N$。所以整个访问都在界内。直接把上界写为 N 会破坏这一步推论，例如 N 为 5 时还会从 4 开始要求四项。

随后用步长为 1 的标量循环处理 $[E,N)$。因为 $0\le r<4$，至多三次。$N<4$ 时第一段为空，整段任务都在这里。$N=0$ 时两个循环都不进入。

## 用一个输出下标检查两份程序

任取 $0\le i<N$，整除的商与余数唯一决定 $i=4k+t$，其中 $0\le t<4$。第一份程序必然执行从 $4k$ 开始的块，而且 $t<N-4k$，恰好通过掩码。第二份程序在 $i<E$ 时用同样的块和位置计算它，否则由标量循环计算它。两份程序都只写一次，都读同一个 $x_i$。

这里还用到了输入输出互不重叠。如果写 $y_i$ 会改变下一次要读的 $x_{i+1}$，整块预读就可能绕开这次更新。此时即便每格都被覆盖，也要重做[依赖检查](../scheduling/order.md)。

这两份程序已经具备可比较的语义。[第 53 章](./controls.md)会检查目标机器怎样实现它们。眼下再回到矩阵。刚才的证明可以对每个 i 分别完成，矩阵乘法里的每个输出却需要合并沿 K 轴的许多贡献。
