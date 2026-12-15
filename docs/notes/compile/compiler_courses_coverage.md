---
order: 99
prev: false
next: false
excludeFromSidebar: true
title: TVM 与 PyTorch Compiler 主题对照
updated: 2026-12-15
---

# TVM 与 PyTorch Compiler 主题对照

同样的一次计算，两个编译器可能在不同阶段作出决定。读[同一层的三种返回方式](./compiler_comparison.md#三种返回方式对照)时，可以用下面的入口找到各自作决定的地方。

## TVM

沿[模型的一次调用](./tvm/01_execution.md)认出调用者和计算函数。要改变两者之间交接的数据，先读 [Relax](./tvm/02_relax.md)与[图融合](./tvm/03_graph_optimization.md)。要知道一张表最终有没有存下来，往下读 [TensorIR](./tvm/04_tensor_ir.md) 与[循环调度](./tvm/05_schedule.md)，再回到[运行时](./tvm/07_runtime.md)查哪块空间在什么时候被谁使用。

## PyTorch Compiler

从[一次编译调用](./pytorch-compiler/01_execution.md)进入[捕获](./pytorch-compiler/02_capture.md)和[特化](./pytorch-compiler/03_specialization.md)。先确定哪一段 Python 交给了编译器，换一组输入后哪些条件仍成立。再看[规范化](./pytorch-compiler/04_normalization.md)、[内部表示](./pytorch-compiler/05_inductor_ir.md)与[生成代码](./pytorch-compiler/06_codegen.md)。涉及跨进程交付或反向计算时，分别查[导出](./pytorch-compiler/07_export_aot.md)与[训练](./pytorch-compiler/08_training.md)。

## 交叉能力

| 想核对的现象 | TVM | PyTorch |
|---|---|---|
| 一段计算跨过了几个函数边界 | [分组与函数组合](./tvm/03_graph_optimization.md) | [捕获边界](./pytorch-compiler/02_capture.md)与[调度融合](./pytorch-compiler/inductor/05_scheduler.md) |
| 一个中间值有没有写到内存 | [内联](./tvm/05_schedule.md)与[运行时分配](./tvm/07_runtime.md) | [物化决定](./pytorch-compiler/inductor/04_lowering.md)与[存储复用](./pytorch-compiler/inductor/07_memory_runtime.md) |
| 为什么选了这一份实现 | [实现选择](./tvm/06_implementation_selection.md) | [候选与生成代码](./pytorch-compiler/inductor/06_kernel_codegen.md) |
| 改动是否真的生效 | [修改和定位](./tvm/08_investigation.md) | [观察与测量](./pytorch-compiler/inductor/00_observability_and_measurement.md) |

两列按同一项观察配对。读到相同的计算结果，仍须分别判断捕获范围、函数边界和存储行为。
