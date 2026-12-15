---
order: 45
title: AscendNPU-IR 源码与优化案例
updated: 2026-12-15
prev: false
next: false
---

# AscendNPU-IR 源码与优化案例

同一块输出，程序里出现了两次。向量计算的结果先由 `hivm.hir.store` 写到目标位置，紧接着 `tensor.insert_slice` 又把切片放回大张量。两条操作究竟要求几次数据搬运？

## 从一次多余的读回开始

[Store 与 InsertSlice](./insert_slice_transfer.md)沿着一块切片检查目标、坐标和后续使用。先看为什么一个本来已经写好的结果会被再次读回，再看编译器需要拿出什么证据才可以跳过一次 Load 的插入。文中对照了比赛方案和实现，给出了不能照搬这一判断的情形。

对“更新一个张量”和“改写一块存储”还不熟悉时，可以先看 [Tensor 切片](../mlir/dialects/tensor/slices.md)和[缓冲化](../mlir/compiler/memory/bufferization.md)。

## 从一条操作读进源码

- [沿 HIVM 向量加法追踪定义与消费](./source_path.md)　从向量加法 `vadd` 出发，找到定义、接口、转换、库调用和集成测试。适合手边有源码、希望弄清一条操作怎样得到实现的读者。
- [HFusion IR](./hfusion.md)　对照几种结构化操作的输入、输出和结果。读到 `outs` 时，先分清它为运算提供了什么，再判断能否从中推出物理存储的位置。

三篇可以独立读。查硬件上的数据通路见[昇腾架构](../../hardware/npu/ascend.md)。理解图中哪些值必须保留，可读[计算图中的值与使用](../../../book/courses/compilation-principles/values.md)和[图融合](../tvm/03_graph_optimization.md)。
