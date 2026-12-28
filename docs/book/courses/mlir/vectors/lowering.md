---
title: 从向量外积到行操作和实际访存
description: 将外积分解成广播、逐行计算与条件选择，追踪高维传送降低，核对两个返回接口。
keywords: lower_outerproduct、convert-vector-to-scf、向量降低、LLVM、连续访问、掩码存储
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 从向量外积到行操作和实际访存

沿[外积实现](../../../../../examples/mlir/tensor-compiler/vectors/results/outerproduct.mlir)走到第一个 `vector.outerproduct`。输入是长度 2 的列、长度 3 的行、2×3 的部分和。假如目标只擅长一维向量，怎样把四轮外积送给它？

## 先让数据和掩码沿同一个维度切片

原来的 A 为 2×4。`%17` 把它转置成 4×2，第 t 个子向量刚好是需要的那一列。B 已经是 4×3，直接取第 t 行。乘积掩码还要从 $(u,v,t)$ 换成 $(t,u,v)$，才能沿同一个 t 切出一张 2×3 的表。

`%22` 用第 0 片和初值计算第一张表。`%26` 取第 1 片时，累加器已经换成 `%22`。另两轮依次接收 `%26` 和 `%30`。四次更新串起来，正好实现本章开头那个关于已累加前缀的等式。

## 再把一次外积拆成两行

应用[进一步展开的模式](../../../../../examples/mlir/tensor-compiler/vectors/schedules/shape.mlir)，在[新程序](../../../../../examples/mlir/tensor-compiler/vectors/results/rows.mlir)里追第一行。`%18` 是 B 的第 0 行。`%19` 为 A 的左上角元素，广播成三份得到 `%20`。`%21` 是旧部分和的第 0 行，`%22` 则是这一行的三个布尔值。不同文件里的编号已经重新分配，需从定义认出各个值。

```mlir
%23 = arith.muli %20, %18 : vector<3xi32>
%24 = arith.addi %23, %21 : vector<3xi32>
%25 = arith.select %22, %24, %21 : vector<3xi1>, vector<3xi32>
```

在有效位置交出刚相加的结果，其他位置保留旧值。第二行也使用 `%18`，但把乘数换成 A 的下一行元素。每个 t 对应两次行更新，四个 t 便有八次。

这里可以先做整数运算再选择。若把同样的手法照搬到读内存，先读三个地址、再丢弃其中两个值，就可能在选择之前越界。需要单独追踪传送。

## 最内层步长决定还能保留哪一种传送

看缓冲化和 `--convert-vector-to-scf` 之后的[程序](../../../../../examples/mlir/tensor-compiler/vectors/results/strides.mlir)。输入矩阵类型中有 `strided<[?, ?], offset: ?>`。即使某一次调用恰好传进连续存储，编译时仍无法从类型推出相邻两列地址只差一项。

在这条[传送降低路径](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp#L1608-L1658)中，可以沿循环看到先检查掩码再执行的标量 `memref.load`。对最内层步长已知为 1 的部分和缓冲，程序还保留了带掩码的一维 `vector.transfer_read` 和写回。三列的数据可以作为一行交给下一层。至于目标是否真的一次取三项，还要再看指令。

## 降秩后的行号检查

看最下方只剩一行的块。局部视图的高度 $h=1$，向量仍有两行，行号 $u=1$ 时三个掩码位全为假。在[直接降低得到的程序](../../../../../examples/mlir/tensor-compiler/vectors/results/fixed-rows.mlir)里找 `%reinterpret_cast_21`。行循环仍执行两次。第二次拿着行号 1 和全假掩码，发出一条一维传送。

这里发生了一次容易漏掉的变化。原先行号沿向量轴变化。拆成一条条行传送后，向量只剩列轴，行号成了固定下标。全假掩码可以解释为什么后面的 LLVM 掩码加载没有启用任何一项。但按这一版[读](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L1303-L1315)和[写](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L1555-L1563)的文字约定，非向量维的下标必须在界内。此时局部视图没有第 1 行，不能拿这份中间结果当作手写传送的依据。

[实验](../../../../../examples/mlir/tensor-compiler/vectors/check.py)保留上面那份对照，执行时在拆行**之前**把二维传送的 `in_bounds` 从 `[true, true]` 改成 `[false, true]`，掩码完全不动。第一项改为假，表示不再向编译器承诺行一定存在。[转换代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp#L194-L241)因此给行号生成检查。在[带检查的结果](../../../../../examples/mlir/tensor-compiler/vectors/results/strides.mlir)中，`%4` 是 h，`%arg7` 是 u。

```mlir
%81 = arith.cmpi sgt, %4, %arg7 : index
```

只有 $h>u$ 才进入包含传送的分支。否则读路径直接给出整行填充值，写路径什么也不写。有效行内再由三位掩码筛选有效列。这样，**是否存在这一行**和**这一行允许读写哪些列**就各有了依据。

## 接回第 44 章的调用者

[随书工程](../../../../../examples/mlir/tensor-compiler/vectors/check.py)对点积、外积两条路径都做了缓冲化、释放插入和机器代码生成。调用者仍按原来的两个入口，分别要求同时返回乘法结果与加偏置结果，或只返回后者。[两组检查](../../../../../examples/mlir/tensor-compiler/vectors/results/matrix.txt)各自覆盖 40 组形状、每组 16 种输入布局组合，包括 K 为空、跨过第一个 K 块、行列同时留尾等情况。

这里验证的是两种程序经得起原接口的这些检查。若只比较它们的运行时间，收缩分解、内存步长、缓冲管理甚至分配成本都会混在一起。下一章先把计算缩到一行，再沿同一入口追查目标选择。
