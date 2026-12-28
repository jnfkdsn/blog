---
title: Affine 依赖查询的三种结果与精度边界
description: 用同一 C++ 查询比较固定距离、步长近似和符号乘法，区分别名假设与分析失败。
keywords: checkMemrefAccessDependence、MemRefAccess、HasDependence、NoDependence、Failure、Presburger、半仿射
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# Affine 依赖查询的三种结果与精度边界

上一节检验了**新顺序**。现在退回一步，把求**原程序依赖**的工作交给 MLIR。先只问一对访问，某次 `affine.store` 会不会写到后面某次 `affine.load` 要读的位置？两个操作在源文件中的顺序刚好相反。

## 为什么要指定循环深度

[查询程序](../../../../../examples/mlir/tensor-compiler/scheduling/deps.cpp)取出每个样本中唯一的静态写、读操作，构造两个 `MemRefAccess`。同一条静态写可以执行很多次。`depth` 用来指定两次动态访问从哪一层开始分开。

```cpp
SmallVector<DependenceComponent, 2> delta;
auto result = checkMemrefAccessDependence(src, dst, depth, nullptr, &delta);
```

对有两层公共循环的[波前递推](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/wave.mlir)，[实际记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/dependence.txt)如下。

```text
store -> load depth 1: HasDependence [1,1] [-1,-1]
store -> load depth 2: NoDependence
store -> load depth 3: NoDependence
```

深度 1 要求写发生在更早的外层迭代，内层顺序不限。两个区间是目标减来源的距离下、上界，和手推的 $(1,-1)$ 一致。深度 2 固定两次行号相同，要求写的列号较小，已经不可能满足 $u=i-1$。深度 3 固定两次迭代坐标相同，写在读之后，也没有本次所问的先写后读。

[实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Affine/Analysis/AffineAnalysis.cpp#L608-L687)为两侧构造从迭代到访问位置的关系，连接它们的公共位置，再加顺序约束、检查是否为空。也就是上面推过的那套方程。距离区间只摘要了某一深度的回答，通常不能恢复整组点对，更不能从一次 `NoDependence` 推出所有深度和所有访问都无依赖。

## 发现一条距离为 1 的边，程序却每次走两步

[第二个程序](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/step.mlir)的 `%start` 是函数参数，这里约定 $1\le start\le8$。

```mlir
affine.for %i = %start to 8 step 2 {
  %v = affine.load %a[%i - 1] : memref<8xi32>
  affine.store %v, %a[%i] : memref<8xi32>
}
```

固定一次调用，写下标全与 start 同奇偶，读下标全与它反奇偶。没有交集。查询却给出 `HasDependence [1,1]`。取 start 为 1，分析可能让写下标 1 和读者迭代 2 配成一对。迭代 2 在真正的循环里不会发生。

关键在[如何构造循环域](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Affine/Analysis/AffineStructures.cpp#L76-L116)。这版实现在步长不为 1 时，对常量下界能引入整数商描述步长。下界不是常量时，这条路径保留范围却放宽了步长约束。把下界直接写成 1 再查一次，两个深度都返回 `NoDependence`。分析所用的域扩大以后，多出候选冲突会阻碍优化。若用这种保守近似去证明没有依赖，则需要放宽后的集合也没有候选。

## 不能建立关系时，问题仍然悬而未决

[第三个程序](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/scale.mlir)在第 i 轮读 `A[i*s]`，写 `A[i]`，i 从 0 到 3，s 由入口给出。只取 0、1、2 三种 s，访问都在八格数组内。s 为 0 时，第 0 轮写出的值以后会被反复读到。s 为 1 时，每轮读自己的格子再写回，没有跨轮依赖。

`affine.load` 接受 `%i * symbol(%s)`，这版查询在两个深度都给出 `Failure`。整数线性约束中的系数需要是常数，这里的 i 和 s 都未知。可以先按某个已知的 s 专门化再查，也可以保留原次序。把查询失败当成无依赖会在 s 为 0 时漏掉真依赖。

若 s 又变成 `indices[i]` 的读取结果，连单个固定参数都没有了。像[间接读取](../../tensor-algebra/indirect/gather.md)那样，还要利用索引数据本身的约束、运行时检查或其他表示。

最后看一处容易漏掉的入口条件。[代码开头](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Affine/Analysis/AffineAnalysis.cpp#L614-L632)在两个 MemRef SSA 值不同时直接返回 `NoDependence`。把共享底层分配的两个子视图原样交给这个查询，得不到一般的别名证明。本章特意让两侧使用同一个 `%a`。接下来先回到纯张量值，研究还没有选定存储方案时，究竟需要计算哪些点。
