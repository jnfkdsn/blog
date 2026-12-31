---
title: 为 my.add_one 实现分块接口
description: 从逐点语义推导迭代范围、结果位置和局部值，分别让自定义操作充当消费者与生产者。
keywords: TilingInterface、ExternalModel、my.add_one、OpFoldResult、tensor.extract_slice、generateResultTileValue
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 为 my.add_one 实现分块接口

[本课的 `my.add_one`](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td) 接受二维 f32 张量，逐项加一，形状不变。[第 40 章的模型](../buffers/interface.md)已经能把它改写为对一块缓冲区的读写。现在想在它还是张量操作时决定一次处理多少项。两个模型可以分别注册到需要它们的工具中。

先考虑一个非零偏移的请求。若 $Y_{ij}=X_{ij}+1$，那么

$$
Y_{r+u,c+v}=X_{r+u,c+v}+1.
$$

右边恰好等于在 X 的同坐标切片上执行一次 `my.add_one`，再取局部位置 $(u,v)$。由这个等式可写出[分块模型](../../../../../examples/mlir/tensor-compiler/scheduling/model.cpp)的全部核心部分。这里限于普通无编码的张量、界内矩形和单位切片步长。

## 用同一份代码处理静态和动态大小

`getIterationDomain` 从输入取得两个尺寸，各构造一个从 0 开始、步长为 1 的 `Range`。

```cpp
for (auto size : tensor::getMixedSizes(b, op->getLoc(), x))
  domain.push_back({b.getIndexAttr(0), size, b.getIndexAttr(1)});
```

`size` 是 `OpFoldResult`。若类型已经给出列数 5，可以拿到一个整数属性。若列数在调用时才确定，就用 SSA 值表示，在 IR 中可以看到 `tensor.dim`。属性中的 5 和 SSA 值在构造切片时占据相同的逻辑位置。

每个点只读自己位置的 X，产生自己位置的 Y。两个迭代轴都声明为 `parallel`。输出映射为恒等，因此 `getResultTilePosition` 检查结果编号为 0 后，原样交还偏移和大小。

## 生成一个新的局部操作

```cpp
SmallVector<OpFoldResult> strides(2, b.getIndexAttr(1));
auto slice = b.create<tensor::ExtractSliceOp>(
    op->getLoc(), x, offsets, sizes, strides);
auto local = b.create<my::AddOneOp>(op->getLoc(), slice.getType(), slice);
return TilingResult{{local}, {local.getResult()}, {slice}};
```

这里选择了 `slice.getType()`。在固定的 $3\times5$ 输入上，靠右下角的那一轮只有两项。同一个循环里的切片又可能保留动态尺寸。若把原结果类型原样复制过来，新操作将要求局部输入和整张结果同形，立刻与它自己的定义冲突。

[第一次运行](../../../../../examples/mlir/tensor-compiler/scheduling/results/add.mlir)直接对 `my.add_one` 分块。它没有 `outs` 操作数，驱动需要准备一张目标张量。借助[第 20.2 节的形状具体化接口](../dialect/reification.md)，驱动可以在计算前就确定结果张量的大小。看循环前的两条 `tensor.dim`，它们从输入取得行数和列数，交给 `tensor.empty`。再到循环体中找输入切片、局部加一和写回。

## 怎样知道反向请求也可用

只运行上面的程序，即使完全没有实现 `generateResultTileValue`，也未必能发现。再给结果接上[一个求平方的操作](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/chain.mlir)，这次对平方分块，要求加一作为生产者融合。平方需要哪个结果块，加一就应当计算同一个迭代块。结果编号为 0 时，反向入口可以直接转给 `getTiledImplementation`。

打开[第二份输出](../../../../../examples/mlir/tensor-compiler/scheduling/results/chain.mlir)。先在内层找到 `my.add_one` 的输入切片，再看 `linalg.generic` 的 `ins`。平方读取的是刚才局部加一的结果。原本位于循环外的整张量加一已经消失。若换成转置，反向入口还须把请求的两轴换回来。

## 分块模型与缓冲化模型如何衔接 {#两种模型怎样接力}

[调度工具](../../../../../examples/mlir/tensor-compiler/scheduling/driver.cpp)在加载 My 方言时附加分块模型。它保留下来的局部操作仍名为 `my.add_one`。下一进程 [`buffer-opt`](../../../../../examples/mlir/tensor-compiler/buffers/model.cpp)重新读入这份 IR，附加缓冲化模型，这时才在块内产生加一的标量循环。新切片的界与循环归纳变量有关，工具也注册了推断这些值边界的接口。

[实调记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/local.txt)中，第一条路径传入五组形状，包括空行、空列。第二条路径固定为 $3\times5$。两条都用连续和带间距的输入，对照逐项加一或先加一再平方，并核对输入存储未被改动。这里用的是可精确表示的小整数值，主要检验坐标、尾块和调用边界。
