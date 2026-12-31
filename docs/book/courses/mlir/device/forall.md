---
title: scf.forall 映射中的资源不足与多余线程
description: 在同一份循环上尝试每组 2、4、6 个线程，区分迭代域条件和数据边界。
keywords: 线程映射、scf.forall、Transform、map_forall_to_blocks、map_nested_forall_to_threads、谓词化
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import Geometry from './Geometry.vue'
</script>

# scf.forall 映射中的资源不足与多余线程

把逐项计算改写成 [`scf.forall`](../../../../../examples/mlir/tensor-compiler/device/forall.mlir)。上一节选择并行层次的工作，这次由程序中的两条注解承担。

```mlir
scf.forall (%b) in (3) {
  scf.forall (%t) in (4) {
    // 对 i = 4*b+t 小于 10 的位置做一次乘加
  } {mapping = [#gpu.thread<x>]}
} {mapping = [#gpu.block<x>]}
```

这里直接操作缓冲区，每次迭代有独占的输出位置。读过[并行分块](../scheduling/blocking.md)的读者还会关心多个张量结果怎样合成。本例进入设备映射时这项工作已经无需表达。不能把仍有张量结果的任意 `forall` 原样交给下面的变换。

## 调度程序选择物理尺寸

[Transform 程序](../../../../../examples/mlir/tensor-compiler/device/map-forall.mlir)先匹配函数，调用 `map_forall_to_blocks` 并指定 `generate_gpu_launch`。它生成启动，用三组覆盖外层。返回的句柄指向新启动。下一条操作才映射其中的并行工作。

```mlir
%mapped = transform.gpu.map_nested_forall_to_threads %launch
  block_dims = [4, 1, 1] sync_after_distribute = false
  : (!transform.any_op) -> !transform.any_op
```

这里用 x、y、z 三个数指定每组线程数。y、z 都取 1。逐项计算结束后组内没有其他线程要消费它的结果，所以允许这里关闭分发后的同步。换成交换程序，不能据此省略生产者与消费者之间的屏障。

<Geometry />

## 线程范围与数组边界为什么需要分别检查 {#六个线程的两个判断}

[四线程结果](../../../../../examples/mlir/tensor-compiler/device/results/threads-4.mlir)中每个线程都对应一次原循环迭代，主体只需要检查 $4b+t<10$。在[六线程结果](../../../../../examples/mlir/tensor-compiler/device/results/threads-6.mlir)中，先判断 $t<4$，进去之后才计算 i 和检查 $i<10$。两道判断来自两个不同的集合。

把组号切到 0。线程 4 满足 $4b+t=4<10$，但原来的第 0 组没有迭代 4。若去掉外层判断，组 0 的线程 4 和组 1 的线程 0 将写同一个位置。即使算出同一个浮点数，也不能拿它作为允许并发写的理由。

再切回组 2，线程 2 满足 $t<4$，却没有第 10 项数据。只保留外层判断也不行。[生成谓词的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/GPU/TransformOps/GPUTransformOps.cpp#L487-L552)关心可用资源相对逻辑范围多出了多少。它没有替输入程序推导数组的业务边界。

## 两个线程能否各做两次

可以设计另一种调度，让物理线程 p 先做 p，再做 $p+2$。这要在程序中增加遍历或展开，还得重审两次工作的依赖。只把 `block_dims` 改成 2，当前变换会[报告需要四份资源却只有两份](../../../../../examples/mlir/tensor-compiler/device/results/too-few.txt)，没有生成这种遍历。

从这三个结果可以判断一次失败发生在哪一层。物理资源与映射不匹配会在应用 Transform 时暴露。原程序少写了数据边界，映射成功以后仍会少一层保护。
