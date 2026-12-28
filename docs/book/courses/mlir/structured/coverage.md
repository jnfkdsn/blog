---
title: 拼接、分块写回与结果的完整覆盖
description: 把拼接分解成两次局部更新，再证明边缘块没有留下未定义的元素。
keywords: tensor.concat、tensor.empty、张量拼接、分块、尾块、边界、循环不变量、tensor.insert_slice
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 拼接、分块写回与结果的完整覆盖

一张新表的左边两列取自 L，右边三列取自 R。L 和 R 都有两行。拼接可以直接写成一条操作。

```mlir
%x = tensor.concat dim(1) %l, %r
    : (tensor<2x2xi32>, tensor<2x3xi32>) -> tensor<2x5xi32>
```

`dim(1)` 指定沿列拼。列数相加，行数必须相同。若改成三个输入，第二个输入的列起点是第一个的宽度，第三个的起点是前两个宽度之和。宽度可以来自运行时的 `tensor.dim`。这些前缀和已经给出了把拼接分解成多次插入的办法。

<span id="空张量的哪些位置能读"></span>

## tensor.empty 的哪些元素已经有确定的值

按[手册](../../../../../examples/mlir/tensor-compiler/structured/README.md)运行 `inputs/concat.mlir` 中的分解，找到[结果](../../../../../examples/mlir/tensor-compiler/structured/results/values.mlir)的 `@join`。改用便于辨认的名字，得到

```mlir
%t = tensor.empty() : tensor<2x5xi32>
%u = tensor.insert_slice %l into %t[0, 0] [2, 2] [1, 1]
    : tensor<2x2xi32> into tensor<2x5xi32>
%x = tensor.insert_slice %r into %u[0, 2] [2, 3] [1, 1]
    : tensor<2x3xi32> into tensor<2x5xi32>
```

这里容易混淆两种“空”。形状为 `2×0` 的张量没有合法的元素坐标。这里 `tensor.empty` 产生的 `%t` 却有两行五列，十个坐标全都合法。[操作定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L257-L285)只提供形状，不保证这些元素是什么值。它也没有保证初始化为 0。第一步插入之后，`%u[0,1]` 已经等于 `%l[0,1]`，`%u[0,2]` 还没有这样的保证。

任选一个要交付的坐标 $(i,j)$，从最后一次插入往回找。若 $j\ge2$，拿到 $R[i,j-2]$。若 $j<2$，从 U 继承 $U[i,j]$，再往前一步得到 $L[i,j]$。所有坐标都能找到来源，没有一个会追到 `%t` 的初始内容。

这里有两个可以分开检查的性质。**覆盖**保证每格有来源，**坐标对应**保证来源正确。把两份输入的左右位置颠倒，重新计算起点，仍能覆盖整张表，却实现了另一种拼接。

## 四个不等大的块怎样拼回整张表

再看[第 1 章的真实分块结果](../../../../../examples/mlir/ir-construction/results/tiled.mlir)。输出形状是 $3\times5$，行步长 2，列步长 3。从起点 $(r,s)$ 出发，这块的高与宽为

$$
h=\min(2,3-r),\qquad w=\min(3,5-s).
$$

| 起点 | 块形状 | 本次增加的格数 | 已有结果的格数 |
|---|---|---:|---:|
| (0,0) | 2×3 | 6 | 6 |
| (0,3) | 2×2 | 4 | 10 |
| (2,0) | 1×3 | 3 | 13 |
| (2,3) | 1×2 | 2 | 15 |

表格相加只检验了数量。要排除重叠和遗漏，给任意坐标 $(i,j)$ 反求块的起点。沿行，每两个位置共用起点 $2\lfloor i/2\rfloor$，沿列，每三个位置共用起点 $3\lfloor j/3\rfloor$。余数给出块内坐标。因为 $i<3,j<5$，这两个余数即使遇到缩短的尾块也不会越界。每个坐标恰好属于一块。

## 为什么内部循环要携带上次的结果

在刚才的 IR 里，`%0` 是 `tensor.empty` 创建的 3×5 张量，`%1` 由 `fill` 填成 5。乘法从 `%1` 取累加初值，逐元素乘 2 的结果则逐块插到另一张表里。后者从 `%0` 开始。

每轮开始，循环携带的张量在**已经完成的块**上等于最终答案。最初没有完成的块，条件自然成立。插入下一块时，新算出的值填满这一块，上一段证明它与已完成的块不相交，所以旧的结论仍成立。内层的 `scf.yield` 把更新结果传到下一列，外层的 `scf.yield` 再把整排行块的进度传到下一排行块。循环结束时，这条性质覆盖全部坐标。

如果每次都向最初的 `%0` 插入，四次计算仍会发生，最后交出的张量却只保证最末两格。即使每个局部矩阵乘法都算对了，整张表也会出错。
