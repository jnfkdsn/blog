---
title: 从操作数形状推导迭代域
description: 用广播和矩阵乘法推导形状到循环的映射，分清求出边界和检查尺寸相容。
keywords: getShapesToLoopsMap、迭代域、迭代空间、仿射映射、左逆、inversePermutation、循环边界、形状推断
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 从操作数形状推导迭代域

编译器展开 `@stamp` 时要生成两个循环。向量有 3 项，目标有 2 行 3 列。把这三项长度按操作数次序列成 $(3,2,3)$。想得到循环边界 $(2,3)$，应该从中挑哪两项？

## 先对坐标求逆，再用到长度上

广播的两条映射拼在一起，回答一次迭代会访问哪些位置。

$$
P(i,j)=(\underbrace{j}_{V},\underbrace{i,j}_{D}).
$$

把三项分别叫 $a,b,c$。已知 $P$ 的结果，取 $b,a$ 就能还原 $i,j$。即定义 $Q(a,b,c)=(b,a)$，有

$$
Q(P(i,j))=(i,j).
$$

这样的 Q 叫 P 的**左逆**。取 $b,c$ 也行。只要三项真的来自同一个迭代点，第一和第三项必然相同。

这里的每一项只选一条原轴，轴上没有加偏移、乘步长或其他计算。在 Linalg 约定的完整轴访问下，读取坐标 $j$ 的那条轴，其长度就应当等于 $j$ 的迭代次数。于是同一个选择规则也能用在长度上。按 $Q$ 从 $(3,2,3)$ 取第 1 项和第 0 项，得到 $(2,3)$。即使标量区根本不用目标元素的旧内容，行数也只能从目标上取得。

## 接口实际选择了哪些轴

构建[张量工程](../../../../../examples/mlir/tensor-compiler/structured/README.md)后，在 `structured` 目录执行

```sh
runs/tensor-opt inputs/maps.mlir --inspect-structured -o /dev/null
```

[打印结果](../../../../../examples/mlir/tensor-compiler/structured/results/maps.txt)中 `stamp` 的 `shapes -> loops` 选出了两个长度，`bounds` 给出了它们的值。中间的 `iterators` 标明这两个轴都可以[并行执行](./iterators.md)。

```text
shapes -> loops (d0, d1, d2) -> (d1, d0)
iterators parallel parallel
bounds 2 3
```

这里的 `d0` 是**排在第 0 位的长度**。回到 `indexing_maps` 的左侧，`d0` 才是第 0 个迭代坐标。看清每条映射的输入是什么，就不会把长度 3 和行号混起来。

[`getShapesToLoopsMap` 的默认实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td#L739-L769)先拼接各个映射，再调用 [`inversePermutation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/AffineMap.cpp#L791-L814)。后者顺序扫描右侧各项。每碰到一个单独出现的维度表达式，就为这个迭代轴记下第一个位置。遇到 `i+j` 这样的组合表达式则略过。所有轴都记到了，才能按迭代器次序读出这些位置。

现在独立读一遍 `@dot` 的三个映射。拼起来是 $(i,k,k,j,i,j)$。先遮住记录，依次找 $i$、$j$、$k$ 第一次出现的位置。$i$ 在 0，$j$ 要到 3，$k$ 在 1。于是把两份输入与初值的六个长度 $(2,2,2,3,2,3)$ 送进 `(d0,d3,d1)`，得到 $(2,3,2)$。实际含义是两行、三列、每格两次乘加。

## 推出循环界以后，还要检查哪些形状约束 {#能选出一组边界-还可能漏掉什么}

把 `@stamp` 中目标的列数改成 4，向量仍是 3 项。$Q(3,2,4)$ 依旧给出 $(2,3)$。可是把这组循环长度送回 P，得到 $(3,2,3)$，第三项与原来的 4 不同。若照此执行，第四列就缺一个合法来源。

反过来，对本节这类由轴投影组成、每条迭代轴都出现的映射，要求 $P(Q(s))=s$ 正好把所有重复出现的轴长约束都补齐了。固定任一条轴，Q 选其第一次出现的长度。P 再把该长度填回每个相关位置。等式成立，当且仅当这些位置都和第一次相等。

在这个全静态的例子里，[结构化操作的验证器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp#L1269-L1329)会报告应为 3 却给了 4。改成 `tensor<2x?xi32>`，程序可以通过验证，[接口甚至仍能报出循环长度 2 和 3](../../../../../examples/mlir/tensor-compiler/structured/results/width.txt)。调用时仍须保证那一维确实是 3。第 37 章会把这项责任写成显式检查。

## 零长度也要参加相容性检查

再把目标改成 `tensor<2x0xi32>`。零列表示每行没有元素。若输入向量也长为 0，域内没有迭代点，形状完全相容。现在特意保留原来的三元素向量。$Q(3,2,0)$ 给出 $(2,3)$，把长度送回 P 仍是 $(3,2,3)$。最后一个 3 与 0 矛盾。

在 20.1.8 中，这份输入却能通过验证。[源码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp#L1276-L1290)在检查访问范围时跳过了长度为 0 的轴。只看[生成的循环](../../../../../examples/mlir/tensor-compiler/structured/results/zero-width.txt)，内层上界还是 3，循环体要往零宽的目标写入。连第一次写入都没有合法位置。到这里已经能判定问题，实验停在 IR，没有执行这段循环。

`?` 表示尚不知道，0 表示已经知道这一轴为空。下一章给新操作写形状检查时，这个区别会直接决定哪些输入应该提前拒绝。

## 完全缺少一个循环界限

[另一个输入](../../../../../examples/mlir/tensor-compiler/structured/inputs/missing-axis.mlir)声明两条迭代轴 $i,j$，打算沿 $i$ 做归约，输入和输出却都只访问 $(j)$。给出所有张量的形状，仍然不知道那一项要重复加多少次。换一个 $i$，整个访问元组都不变，所以连左逆也不存在。

用 `mlir-opt inputs/missing-axis.mlir` 可见[第一条诊断](../../../../../examples/mlir/tensor-compiler/structured/results/rejections.txt)要求形状到循环的映射存在。给输入增加一个真实的行轴，并把这条映射改成 $(i,j)$，就得到下一节的按列求和。

这套推导刻意限定在投影与置换。组合表达式并非一律非法。例如卷积中窗口位置会访问 $w+r$，只要能在别处找齐 $w$ 与 $r$ 的范围，就还能安排循环。那时要另算访问的最大位置，不能把 $w+r$ 当成一条尺寸相等的轴。
