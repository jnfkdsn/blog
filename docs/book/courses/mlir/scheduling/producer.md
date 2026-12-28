---
title: 循环初值为何挡住生产者融合
description: 沿原始 DPS 的使用链定位融合失败，把 C 改为显式输入后重新检查归约与两个出口。
keywords: DPS、destination passing style、fuse_into_containing_op、scf.for 初值、定义使用链、生产者融合
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 循环初值为何挡住生产者融合

回到逐函数调度的第二条诊断。我们已经在每个函数中找到了一个乘法和一个内层循环。局部加法确实需要乘法的结果，为什么工具仍然找不到能融合的使用者？

## 从乘法结果出发，第一步走到哪里

打开[只分块、未融合的版本](../../../../../examples/mlir/tensor-compiler/scheduling/results/tile.mlir)。在 `@last` 里，原操作把偏置放在 `ins`，C 放在 `outs`。区域读取输出元素的旧值，加上偏置。分块后，把数字名改成它们的含义，可以读出下列关系。

```text
%C = linalg.matmul ...
%Z = scf.for ... iter_args(%rows = %C) {
  %row = scf.for ... iter_args(%acc = %rows) {
    %piece = tensor.extract_slice %acc[...]
    ...
  }
}
```

若沿 `%C` 的直接使用向下查，先到外层 `scf.for` 的初值操作数。内层循环中的切片使用 `%acc`，它是内层的块参数。两者之间确实存在数据传递，但不会自动在 `%C` 的使用列表里增加一条“内层切片”。

这里要把[第 6 章的循环携带值](../representation/loop-carried-values.md)与[第 2 章的直接使用](../representation/ir-model.md)放在一起看。第二轮的 `%acc` 还带有前一块已经写入的 Z。直接把所有 `%acc` 都换回 `%C`，会把先前的更新抹掉。

## 查找条件比语义上的依赖更窄

[这版融合操作](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L976-L1009)在候选生产者中寻找在指定容器内有使用的项。它用 `isAncestor` 检查容器是否包含使用操作，也允许使用者正是容器本身。这里指定的是内层循环，外层循环在它之外。`@both` 又多出一个 `return` 使用者，同样在容器外。

检查在选择下一项时就停下，没有走到结果切片的生成。这与[步长为 2 的拒绝](./swap.md)不同。后者已经拿到了直接读取生产者结果的切片，缺少传递步长的能力。

## 分开要读的 C 与要组装的 Z

用[一次限定于这两个区域的改写](../../../../../examples/mlir/tensor-compiler/scheduling/split.py)，把 C 变成第二个输入，给 Z 单独提供相同形状的空目标。观察[改写后的区域](../../../../../examples/mlir/tensor-compiler/scheduling/results/separate.mlir)，三个块参数按顺序分别拿到偏置、C 和空目标里的值。加法只读前两项，最后一项没有使用。

两份程序为何等价？原来每个位置读 $C_{ij}$ 和 $b_j$，写 $C_{ij}+b_j$。现在读同一对值，输出映射仍为恒等，写域覆盖完整矩阵。空目标的旧值没有进入计算。M 或 N 为零时两边都没有待写位置。形状断言、D 的只读约定、矩阵乘法的初值和函数返回顺序都没变。若原区域还会读目标的其他状态，这个特定改写就需要重新推导。

这次内层要从 `%C` 直接取输入块。循环参数只负责记住已经组装的 Z。再用[相同脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/each.mlir)，融合成功，在[实际结果](../../../../../examples/mlir/tensor-compiler/scheduling/results/each.mlir)里能看到完整 k 范围的两份输入切片与 D 的目标切片。

## 融合成功不承诺原操作消失

[效果声明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L1070-L1077)消耗生产者句柄，只读容器句柄，并交出融合所得的操作与新的容器句柄。消耗生产者句柄并不表示可以把原生产者的所有使用都删光。`@both` 的返回语句仍然需要 C。规范化以后，原乘法在 `@last` 里消失，在 `@both` 里保留。

## 找到直接使用者以后，谁检查切片步长

把[第 47 章的两个切片](./swap.md)交给同一个融合操作。这次用[整个函数作容器](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/stride.mlir)，两个切片都直接读乘法结果。两者的偏移、大小相同，取的列却分别是 1、2 和 1、3。

让 A、B 全为零，乘法结果就等于初值矩阵。把初值每一行都写成 `[0,1,2,3,4]`，读出的数就告诉我们取了哪一列。[实际调用](../../../../../examples/mlir/tensor-compiler/scheduling/results/local.txt)分别读取两个结果的第二项。

| 路径 | 相邻两列 | 隔列取两项 |
|---|---:|---:|
| 原程序 | 2 | 3 |
| 第 47 章的 Tensor 辅助函数 | 2 | 3 |
| 本节的 Transform 融合 | 2 | 2 |

第 47 章的辅助函数先查步长，保留了第二个切片。[LLVM 20.1.8 的这条 Transform 路径](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L731-L758)直接取出偏移和大小，交给 `generateResultTileValue`。两份请求传下去的参数完全相同，生成的两次局部乘法都取了相邻列。此时错误已经发生。公共子表达式消除只让它更显眼，[最终两处返回同一个值](../../../../../examples/mlir/tensor-compiler/scheduling/results/stride.mlir)。

本章的偏置程序沿两个轴都按单位步长取块，可以交给这条路径。若要把脚本用于新的输入，首先要确认每个待替换的切片都符合这个前提。下一章就把适用条件和失败时的行为写进一个可复用的调度操作。
