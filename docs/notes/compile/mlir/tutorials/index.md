---
order: 50
title: 贯通教程
updated: 2026-12-14
excludeFromSidebar: true
---

# 贯通教程

每篇教程从一个程序出发，沿着它的计算、表示或执行过程读下去。各篇在整门课中的位置见[顺读目录](../chapter_plan.md)。

## 从一段 IR 到工具

[从算法读懂 MLIR](./reading_ir.md)用动态长度数组的正数累加说明分支、循环与内存效果。先看懂结构化循环中传给下一轮的值，再在转换后的控制流里认出它。

[实现并测试一个小 Pass](./first_pass.md)从删除加零的规则走到函数 Pass、注册、工具和回归测试。只想先看输入输出，可读[加零消除](../compiler/transforms/index.md)。想让工具认识一种新的操作，则从[自定义方言](../compiler/ir_definition/dialect_basics.md)开始。

## 跟着一次计算走到执行

[矩阵加法](./pipelines/overview.md)把 Tensor、Linalg、缓冲区和循环连在一起。[Linalg 到 CPU](./pipelines/cpu.md)继续读函数签名、动态布局、C 调用和数值检查。想知道一份外部程序是怎样被导入的，可以从[实际前端](./pipelines/frontend.md)进入。

[归约、矩阵乘法与 Attention](./kernels/index.md)从算法本身追到读写。先看稳定的 Softmax 怎样分成几段，再比较把这些工作集中到一行会改变哪些存储。接着看矩阵调度和在线更新。
