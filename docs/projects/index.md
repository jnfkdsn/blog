---
order: 0
prev: false
next: false
---

# 项目实战

## 教学编译器

[Toy Compiler](../../examples/traditional/README.md)从源文件一路生成 x86-64 汇编。想看一次赋值怎样改变返回值，可以先运行[同名变量实验](../../examples/traditional/workshop/labs/01-project.md#reference)，沿绑定树、普通图和 SSA 查到最后的机器指令。[复现手册](../../examples/traditional/GUIDE.md)列出了对照程序与运行条件。

自己实现时，取[独立工程](../../examples/traditional/workshop/labs/01-project.md#workshop)，用自己的代码交出第一个程序。也能从[一张给定的图](../../examples/traditional/workshop/labs/02-graph.md)接手，专门实现数据流或 SSA。三次阶段实践见[传统编译原理](../book/courses/traditional-compiler/index.md)。

## 还原一次真实编译

从[同一个模型的三种返回方式](../notes/compile/compiler_comparison.md)出发，对照 TVM 和 PyTorch 各自的生成程序。切换到 [Inductor 实验与参考结果](../notes/compile/pytorch-compiler/inductor/reference_results.md)可以继续检查计算、存储和调用边界。

## 追踪算子性能

先读 [CUDA GEMM](../posts/GEMM.md) 与 [Tensor Core GEMM](../posts/tensor_core_gemm.md)，再看 [Triton GEMM](../posts/triton_gemm.md)。核对数据类型、矩阵尺寸和设备后再比较同一条件下的结果。完整记录见[工程实践](../posts/index.md)。
