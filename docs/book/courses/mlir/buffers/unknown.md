---
title: 缺少缓冲化模型时，转换在哪里停下
description: 撤下外部模型，分清识别操作、接入分析、保留未知操作和完成转换。
keywords: 模型注册、方言依赖、allow-unknown-ops、to_tensor、to_memref、bufferization、部分缓冲化
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 缺少缓冲化模型时，转换在哪里停下

把同一份 `my.add_one` 交给能解析它、能推断类型，却没有装入缓冲化模型的工具。函数类型信息仍在，足以生成上一节的循环吗？

## 保留操作定义，撤下一个外部模型

按[手册](../../../../../examples/mlir/tensor-compiler/buffers/README.md)构建后，在工程根目录执行

```sh
runs/buffer-opt --no-model inputs/add.mlir \
  '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map'
```

`--no-model` 是这个教学驱动专设的第一个参数。它只去掉 `my.add_one` 的接口扩展。两个对照都指定 `identity-layout-map`，以便边界保持紧凑布局。若省去它，本例的参数会带动态步长与偏移。这是函数边界策略的差别。输入照常经过解析和验证，随后报告 [`op was not bufferized`](../../../../../examples/mlir/tensor-compiler/buffers/results/missing.txt)。形状推断能确定循环范围，却没有说明实现打算沿用哪一份输入，也没有提供把操作换成存储读写的代码。

这与[驱动](../../../../../examples/mlir/tensor-compiler/buffers/model.cpp)中另外两项注册有关。`registry.insert` 让工具认识所需方言，扩展回调把模型挂到操作上。模型还会引入原始程序里没出现过的 `scf.for`。本驱动在加载 My 方言的扩展时预先加载 SCF，并注册 SCF 自己的缓冲化模型。编写常规 Pass 时应在 `getDependentDialects` 中声明会产生的方言。仅把方言名字放进注册表，并不保证它已在改写开始前加载。

## 允许未知操作时，张量与缓冲区在哪里转换 {#接受暂时的边界}

给上面的参数串追加 `allow-unknown-ops`。在本版[部分转换结果](../../../../../examples/mlir/tensor-compiler/buffers/results/unknown.mlir)中，`@step` 大致变成

```mlir
%t = bufferization.to_tensor %arg0
     : memref<2x2xf32> to tensor<2x2xf32>
%u = my.add_one %t : tensor<2x2xf32>
%m = bufferization.to_memref %u
     : tensor<2x2xf32> to memref<2x2xf32>
return %m : memref<2x2xf32>
```

入口已经收到缓冲，未知操作还需要张量，所以先从缓冲取得张量表示。另一端遇到需要 MemRef 的使用者，再把张量接回去。只看这两条桥接操作，既没有得到加一的实现，也不能认定真实执行时一定发生两次复制。

`allow-unknown-ops` 对分阶段接入方言很有用。后续仍要给出剩余操作的实现，处理它对读写和别名的要求，再消除多余的边界。若目标是本章能运行的 CPU 程序，函数签名变成了 MemRef 远远不够。

## 从单个模型回到完整函数

恢复扩展以后，读[`@step` 的返回](../../../../../examples/mlir/tensor-compiler/buffers/results/top-down.mlir)，它直接把 `%arg0` 交还。这个形态精确反映了原地决策。若宿主同时对输入和返回值各释放一次，就会归还同一块存储两次。下一章要为跨函数交付补上这一部分约定。
