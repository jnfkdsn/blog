---
title: 核函数抽离与 gpu.launch_func 的符号引用
description: 把一个区域改写成独立设备函数，从外部值的定义位置推导两份参数表。
keywords: kernel outlining、gpu.module、gpu.func、gpu.launch_func、符号引用、常量下沉
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 核函数抽离与 gpu.launch_func 的符号引用

到目前为止，[交换程序](../../../../../examples/mlir/tensor-compiler/device/exchange.mlir)仍像一份普通的嵌套程序。宿主计算长度，深处的线程直接使用 `%n`。一旦要分别编译宿主和设备，设备函数就不能继续引用宿主函数里某个 SSA 值的名字。哪些值要从宿主传，哪些可以留给设备自己产生？

## 把启动体变成单独的定义

在实验目录执行 `mlir-opt exchange.mlir --gpu-kernel-outlining`。[输出](../../../../../examples/mlir/tensor-compiler/device/results/exchange-outlined.mlir)有两处显眼的变化。先读最外层结构，省略号表示暂不展开的部分。

```text
module
  func.func @exchange
    ...
    gpu.launch_func async [...] @exchange_kernel::@exchange_kernel
        blocks in (...) threads in (...) args(...)
    ...
  gpu.module @exchange_kernel
    gpu.func @exchange_kernel(...) workgroup(...) kernel
      ...
      gpu.return
```

`::` 左边的符号选择设备模块，右边在模块内选择核函数。恰好同名，查找却分两层。回到宿主后，启动仍然知道何时提交、启动多大的网格、传入哪些实参。设备模块可以单独选择目标。宿主并没有把整个循环体当成普通 CPU 函数来调用。

## 区域参数、外部引用与工作组存储

[抽离实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/GPU/Transforms/KernelOutlining.cpp#L176-L217)先收集在区域内使用、定义在外面的值。用保持插入次序的集合去重，再按顺序为普通形参准备类型。复制主体时把原引用换成新形参。看一条贯穿两端的链。

```text
宿主的 memref.dim → %dim → launch_func 的第一个实参
                              ↓
设备函数的 %arg0 → arith.cmpi ult 的上界
```

原来代表线程、组号和组宽的区域参数，进入新函数后可由 `gpu.thread_id`、`gpu.block_id` 与 `gpu.block_dim` 取得。工作组存储仍由函数的 `workgroup` 声明提供。`%arg6` 虽然也有参数编号，却没有对应的第七个启动实参。启动所依赖的令牌只决定提交次序，同样不交给设备计算。

## 先下沉常量，边界会移动

在抽离之前多运行一次 `--gpu-launch-sink-index-computations`。对照[第二版](../../../../../examples/mlir/tensor-compiler/device/results/sink-outlined.mlir)中的常量位置。

| 抽离前所做的事 | 抽离后核函数的普通形参，按顺序 |
|---|---|
| 直接抽离 | N、dx、浮点零、整数 1、整数 4、dy |
| 先下沉 | N、dx、dy |

在第二版，设备函数内部可以找到三个 `arith.constant`。宿主仍可能需要相同的常量，例如设置组宽。这里的下沉允许在使用端重新构造值，不要求删除宿主上的定义。

为什么还要传 N，设备不是已经拿到 dx 的描述符了吗？人能从调用关系推导出两者的长度相等。这次抽离只处理原来出现的引用，没有把上界表达式改写成查询新参数维度。把 N 也省掉还需要一个保持形状关系的变换。

这里产生了一个可以检验的预言。两次计算应该逐项相同，实际启动时第二版却应该少传三个标量。为了在调用处认出这个变化，先看设备模块如何交到宿主手中。
