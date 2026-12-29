---
order: 0
---

# 工程实践

课程配套的源程序、运行环境和参考结果集中在[实验中心](../../examples/labs/index.md)。想独立构造一台编译器，可以从[项目路线](../../examples/traditional/workshop/labs/01-project.md)开始。

## 从程序或源码开始

- [从树生成控制流图](../book/courses/traditional-compiler/control-flow/from-tree.md)　把相同输入分别交给树解释器和块执行器，核对结果与调用记录。
- [Store 与 InsertSlice](../notes/compile/npu-ir/insert_slice_transfer.md)　从比赛中的冗余搬运追到编译器插入 Load 的条件。
- [修改 Relax 和 TensorIR](../notes/compile/tvm/08_investigation.md)　同一项改动放在不同位置，怎样看出它到底有没有生效？
- [项目实战](../projects/index.md)　查找可以接续的完整程序和测量记录。

## 算子优化

- [Reduce 优化实践](/posts/reduce)
- [Softmax 算子实现与优化](/posts/softmax)
- [Transpose 访存优化](/posts/transpose)
- [CUDA 矩阵乘法](/posts/GEMM)
- [Tensor Core GEMM 实践](/posts/tensor_core_gemm)
- [Triton GEMM 优化](/posts/triton_gemm)

## 相关地图

- [算子编程与优化](/notes/kernels/)
- [模型与推理系统](/notes/inference/)
