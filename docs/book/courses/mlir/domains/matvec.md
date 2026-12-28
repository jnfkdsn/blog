---
title: CSR 矩阵向量乘法的循环生成
description: 由索引映射和压缩区间推导内层循环，沿迭代携带值证明空行会保留初值。
keywords: SpMV、CSR、sparse-reinterpret-map、sparsification、稀疏归约、scf.for、iter_args
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# CSR 矩阵向量乘法的循环生成

[矩阵向量乘法](../../../../../examples/mlir/domains/matvec.mlir)接收上一节的矩阵 $A$、向量 $x=[3,5,7,11,13]$，以及初值 $b=[1,7,-2]$。要求把乘积累加到初值上。

$$
y_i=b_i+\sum_{j=0}^{4} A_{ij}x_j.
$$

这里先在实数算术下推导，样本中每一步也都能用 `f32` 精确计算。[浮点例外](./absence.md)会改变可以省略的项。

## 从稠密下标到数据槽

源程序中 `linalg.generic` 的三张映射分别为 $(i,j)$、$(j)$、$(i)$，两个迭代器依次是并行、归约。逻辑坐标 $j$ 同时决定矩阵的列和向量的访问。稠密做法可以逐一走过五列。压缩存储下，给定 $i$，最容易枚举的是这行的槽 $p$。

缺项的乘积都为零，删除这些加数不会改变实数和。又因为这一行的记录唯一，所有存下的项各取一次便恰好覆盖所需项。由此得到可直接执行的循环。

```text
for i in 0 ..< 3:
    acc = b[i]
    for p in pos[i] ..< pos[i+1]:
        j = crd[p]
        acc = acc + values[p] * x[j]
    y[i] = acc
```

第 0 行访问槽 0、1，读向量的第 0、3 项，得到 $1+2\times3-1\times11=-4$。如果写成 `x[p]`，第二次乘的是 5，结果会是 2。第 2 行又必须通过槽 2 找回第 1 列，得到 $-2+4\times5=18$。这两处都能把同一类错误暴露出来。

## 转换必须先选定迭代顺序

直接对输入执行 `--sparsification`，这版工具[仍留下 `linalg.generic`](../../../../../examples/mlir/domains/results/encoding.txt)。在[模式的匹配条件](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SparseTensor/Transforms/Sparsification.cpp#L1401-L1417)里，生成循环前会检查操作是否已经安排了迭代顺序。`sorted` 在这里标记的是调度步骤已经完成，与某行的列号有序是两件事。

```sh
mlir-opt matvec.mlir --sparse-reinterpret-map --sparsification
```

前一步把存储层级与计算的索引对应起来，安排循环次序。后一步才能在[输出的 `matvec`](../../../../../examples/mlir/domains/results/csr-loops.mlir)里发出两层 `scf.for`。先找到 `sparse_tensor.positions` 和 `sparse_tensor.coordinates`，它们都写着 `level = 1`。再顺着使用处读。两次加载位置数组给出内层上下界，加载坐标数组的结果则流向向量的 `memref.load`。这条使用链恰好实现了 `x[crd[p]]`。

## 空行的答案由零次迭代决定

内层循环的结构可缩写为

```mlir
%sum = scf.for %p = %begin to %end step %one
    iter_args(%acc = %initial) -> (f32) {
  // 根据 %p 取得 %a 和 %x
  %prod = arith.mulf %a, %x : f32
  %next = arith.addf %acc, %prod : f32
  scf.yield %next : f32
}
```

执行了 $k$ 次循环后，累加器正好包含初值和这一行前 $k$ 个槽的贡献。初始时只有 $b_i$，每次 `yield` 多交回一项，因此结论对所有 $k$ 成立。第 1 行有 `begin = end = 2`，$k$ 最终仍是 0。[循环携带值的规则](../representation/loop-carried-values.md)让 `%sum` 直接取初值 7。外层依旧完成这行的写回。

[实测输出](../../../../../examples/mlir/domains/results/csr.txt)为 $[-4,7,18]$。若用全零初值测试，即使把空行误置零，也会得到正确答案。保留一个非零初值，就能同时检查“没有乘积”和“没有结果”有没有被混为一谈。
