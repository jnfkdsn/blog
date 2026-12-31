---
title: 实现稀疏前向分析的传递函数
description: 把常量、加法和乘法接到 SparseForwardDataFlowAnalysis，逐步分清转移与合流。
keywords: SparseForwardDataFlowAnalysis、visitOperation、setToEntryState、Lattice、propagateIfChanged、稀疏分析
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 实现稀疏前向分析的传递函数

打开 [Flow.cpp](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)，先沿 `--course-multiple` 这条路径读。它实现了前面手算的低四位分析。整套工具还支持另一种性质，两种实验分别创建求解器。阅读这一节时 `Yes` 始终表示“16 的倍数”。

## 谁决定格的顺序

```cpp
enum Kind { Empty, Yes, Any };
```

枚举顺序就是这次选择的包含顺序。`Fact` 中的 `join(a,b)` 返回 `std::max(a.kind, b.kind)`。这里的最大值比较三个枚举编号，完全不比较两个运行时整数。默认构造得到 `Empty`，相等比较也只看这项编号。

把 `Fact` 装进 `dataflow::Lattice<Fact>` 得到 `State`。这个外层对象有锚点，保存当前的 `Fact`，还知道状态变化时怎样通知依赖者。若想改成能区分十六种余数的集合，就需要重新选择表示、相等比较和合流，不能继续照搬“取较大编号”。

## 稀疏分析如何使用操作数的格状态 {#一条操作会收到什么}

稀疏基类处理控制流，普通有结果的操作才来到 [`Forward::visitOperation`](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)。用 `%next = arith.addi %t, %step` 为例，`args[0]` 和 `args[1]` 指向输入格，`out[0]` 指向 `%next` 的格。即使两项操作数是同一个值，操作数位置仍有两个。

| 操作 | 得到 `Yes` 的条件 | 理由 |
| --- | --- | --- |
| i32 整数常量 | 有符号值除以 16 余 0 | 低四位全零 |
| 普通整数加法 | 两个输入都保证整除 | 和与截断量都能整除 |
| 普通整数乘法 | 至少一个输入保证整除 | 乘积和截断量都含因子 16 |

后二者先检查两个输入是否都有贡献。若没有，传回 `Empty`。收到两个输入之后，加法恰好可以复用 `Fact::join`，乘法恰好可以取较小编号。它们有不同的理由。**加法在组合两个同时出现的操作数，合流在覆盖若干条可能路径。** 换成乘法，就能看清这两个动作没有通用的等号。比如 $16\times 3$ 可以证明整除，而在 16 和 3 之间选择一个结果就不能。

如果两个因子都没有这项保证，乘积也可能是 16，例如 $4\times4$。只读两项 `Any` 时还允许 $3\times3$，所以只能给出 `Any`。这里损失的精度来自输入表示。

## 旧格值什么时候变化

在普通单结果 i32 操作上，最后两行是

```cpp
Fact fact = transfer(op, args);
propagateIfChanged(out[0], out[0]->join(fact));
```

第一行只计算这次传来的贡献。第二行先把它合入已有状态，再报告是否变化。这里有两个同名的 `join`。[外层的成员方法](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlow/SparseAnalysis.h#L85-L146)调用 `Fact` 的静态方法，若结果没变，返回 `NoChange`。否则更新保存的值，返回 `Change`。`propagateIfChanged` 据此决定是否发通知。

对于分析范围外的输入，基类可以调用 `setToEntryState`。我们的实现将 `Any` 合进去。没有专门处理的普通运算也给出保守结果。这里的入口状态描述来自外部的任意贡献，和刚分配一个格时还在等待的 `Empty` 不同。

## 让实现自己暴露一次精度损失

在 `analysis` 目录把 [stride.mlir](../../../../../examples/mlir/scalar-compiler/analysis/inputs/stride.mlir) 另存一份。把步长常量 8 换成下面两条操作，其他地方继续用 `%step`。

```mlir
%four = arith.constant 4 : i32
%step = arith.muli %four, %four : i32
```

用 `"$opt" 文件名 --course-multiple --course-solve`，再加一次前置 `--canonicalize` 对照。[两份 IR 和实际查询结果](../../../../../examples/mlir/scalar-compiler/analysis/results/product.txt)已经并排列出。第一次 `Forward` 在乘法处只读取自己的两个格。配套的常量分析即使知道结果等于 16，也没有把这个数字自动注入 `Fact`。第二次若 IR 中已经出现字面常量 16，常量转移就能直接识别它。对照时先看输入到达传递函数时长什么样，再判断分析之间共享了哪些信息。
