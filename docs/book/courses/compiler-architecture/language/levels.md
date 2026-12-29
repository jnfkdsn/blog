---
title: 从索引映射到机器指令的广播轴
description: 沿同一处读取走过 Linalg、循环、地址和汇编，辨认每一层引入的决定。
keywords: Linalg、索引映射、迭代域、MemRef、LLVM、寻址
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import AxisAddress from './AxisAddress.vue'
</script>

# 从索引映射到机器指令的广播轴

让一个向量给方阵的每一行加一个数。只把“行”改成“列”，函数的三个参数和最后那条浮点加法都可以保持原样。真正改变的只有向量元素的来源。这个差异小得足以一直追踪到一条机器指令。

[本节实验](../../../../../examples/compiler-architecture/representations/README.md)从两段手写的 MLIR 出发。这里主动选定了连续矩阵和互不重叠的结果空间。上一章的框架导出用来研究另一处边界，两份实验之间没有假定存在一条自动转换管线。

## 一张图与一个迭代域

在图上，节点 $Z$ 使用 $X$ 和 $v$。若操作定义为 `add_per_row`，看名字和定义就能判断沿哪条轴取数。若希望编译器用一套方法处理许多操作，可以把共同结构写得更明确。

令 $D=\{(i,j)\mid 0\le i,j<2\}$。每个点做一次标量加法。给三个数组各配一条从迭代点到数组坐标的映射。按行版的 [`linalg.generic`](../../../../../examples/compiler-architecture/representations/bias.mlir) 中有

```mlir
indexing_maps = [affine_map<(i,j) -> (i,j)>,
                 affine_map<(i,j) -> (i)>,
                 affine_map<(i,j) -> (i,j)>],
iterator_types = ["parallel", "parallel"]
```

三条映射分别给 $X$、$v$ 和 $Z$。改第二条为 `(i,j) -> (j)` 就得到按列版。算术体不知道自己正在第几行，只对送进来的两个标量做 `arith.addf`。在这里每一点写不同的结果位置，结果也不会覆盖将来要读的输入。因此先算哪一行都可以。两条 `parallel` 声明不能单独替调用者排除存储重叠。

<AxisAddress />

## 循环把迭代次序定了下来

运行 `--convert-linalg-to-loops --lower-affine`，在[两份循环](../../../../../examples/compiler-architecture/representations/results/loops.mlir)里都能找到外层 `%arg3` 和内层 `%arg4`。它们分别是 $i$ 和 $j$。两份函数的关键差别为

```mlir
// row
%1 = memref.load %arg1[%arg3] : memref<2xf32>
// column
%1 = memref.load %arg1[%arg4] : memref<2xf32>
```

行优先的这次实现中，按行版的向量下标在内层保持不变。现在很容易提出“把读移到内层外面”的候选。要真的移动，还需排除循环中的写会改变那次读。即使实验调用者确实提供了独立数组，实施变换的编译器也需要有依据使用这项事实。

## 地址与指令还留下了什么

令 $p$ 为向量有效起点的字节地址。本例步长是 1，每个 `f32` 占 4 字节。两次读取分别落在 $p+4i$ 与 $p+4j$。[LLVM IR](../../../../../examples/compiler-architecture/representations/results/bias.ll) 用 `getelementptr float` 按元素计算地址。到了[这一版 x86-64 汇编](../../../../../examples/compiler-architecture/representations/results/bias.s.txt)，可以在两个内层循环里读到

```text
row       addss  (%rcx,%rdi,4), %xmm0
column    addss  (%rcx,%r10,4), %xmm0
```

这两处 `%rcx` 都指向向量。关键证据是哪个循环更新了变址寄存器。前者的 `%rdi` 在换行时加一，后者的 `%r10` 每经过一次内层就加一。只按寄存器名字猜它是第几个维度，在另一次分配寄存器后就可能猜错。

取 $X=[[1,3],[5,9]]$ 和 $v=[-2,-7]$。实际从两个 C 入口调用，位置 $(0,1)$ 分别得到 1 和 $-4$。操作名可以消失，取数规则却以寻址方式保留了下来。

高层表示直接说明了每一点需要什么。循环又选定了遍历次序，底层进一步确定了地址计算和指令。在这个很小的例子上还能逆向认出广播。遇到向量化、分块、循环展开，重建同一条映射的成本可能很高。**“还可以从程序行为看出区别”与“下一项优化可以方便地利用这个区别”之间还有一段距离。**
