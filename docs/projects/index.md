---
order: 0
prev: false
next: false
---

# 项目实战

## 教学编译器

[源码与运行说明](../../examples/traditional/first/README.md)包含三个可以分别核对的环节。先用声明编号解释执行一棵树，再把它翻译成普通 CFG，最后用单独的 MLIR 输入观察合流和回边传值。三部分的输入和输出可对照[传统编译原理](../book/courses/traditional-compiler/index.md)。

## 还原一次真实编译

从[同一个模型的三种返回方式](../notes/compile/compiler_comparison.md)出发，对照 TVM 和 PyTorch 各自的生成程序。切换到 [Inductor 实验与参考结果](../notes/compile/pytorch-compiler/inductor/reference_results.md)可以继续检查计算、存储和调用边界。

## 追踪算子性能

先读 [CUDA GEMM](../posts/GEMM.md) 与 [Tensor Core GEMM](../posts/tensor_core_gemm.md)，再看 [Triton GEMM](../posts/triton_gemm.md)。核对数据类型、矩阵尺寸和设备后再比较同一条件下的结果。完整记录见[工程实践](../posts/index.md)。
