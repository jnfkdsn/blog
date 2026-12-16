# AI Compiler

把一个模型交给编译器，最后拿到的可能是许多函数、几次库调用和一段负责调度它们的程序。要读懂这样的系统，可以跟着一次调用走进去，也可以亲手构造其中的一小段。

## 跟着模型走一遍

从[技术全景](../../notes/compile/stack.md)认清模型、编译器、运行时与机器各自的工作。再读 [TVM 的第一次执行](../../notes/compile/tvm/01_execution.md)，对照生成的函数和运行时真正发生的调用。

如果调用者还要取出一个中间结果，原来的优化还能做吗？[AI 编译通用原理](../courses/compilation-principles/index.md)从接口约定讲到图中的值与使用。想看一个模型连续调用时输入怎样改变，可以走[从连续生成到程序复用](./paths/shapes.md)这条路线。

## 自己构造编译器

能读懂函数、赋值、条件和循环，就可以从[传统编译原理](../courses/traditional-compiler/index.md)开始。两个函数都把 7 交给外部，为什么最后返回了两个不同的数？一路读到 SSA，可以继续看[数组视图与别名](../courses/traditional-compiler/storage/views.md)，再到[项目实践](../courses/traditional-compiler/project/first-compiler.md)查一次错译。想让编译器自己构造 SSA，就从这次实践的[最后一条减法](../courses/traditional-compiler/construction/reaching.md)继续，算出支配关系，给变量改名，再[检查结果](../courses/traditional-compiler/construction/verify.md)。

有了一份能运行的 SSA，再让[优化器](../courses/traditional-compiler/optimization/constants.md)改写它。一次删边要怎样[修复 φ](../courses/traditional-compiler/optimization/prune.md)？把比较移出循环[能少做多少次运算](../courses/traditional-compiler/optimization/cost.md)？也可以去 [MLIR](../courses/mlir/index.md) 从一棵树构造两种控制流。

从[一次过程调用](../courses/traditional-compiler/backend/calls.md)接着走，把 SSA 变成机器操作，给活值选择位置，再把[生成的目标文件交给宿主](../courses/traditional-compiler/backend/load.md)。如果函数算错了，可以[沿调用现场查回第一次错误翻译](../courses/traditional-compiler/backend/diagnose.md)。

想把“算出了同样的结果”说得更严谨，可以进入[编程语言与程序语义](../courses/programming-languages/index.md)，从[求值推导](../courses/programming-languages/operational/judgments.md)走到[代换与环境的对应](../courses/programming-languages/functions/readback.md)。接着沿[同一位置上的两次写入](../courses/programming-languages/effects/commute.md)推导交换条件，再看[循环向量化](../courses/traditional-compiler/optimization/vectorization.md)如何处理可能重叠的内存。

## 深入一个系统

- [TVM](../../notes/compile/tvm/index.md) 从模型、张量调度一路走到执行与源码修改。
- [PyTorch Compiler 与 Inductor](../../notes/compile/pytorch-compiler/index.md) 从捕获 Python 程序到循环、内核和内存复用。也可以[对照 TVM 与 PyTorch 的主题](../../notes/compile/compiler_courses_coverage.md)。
- [Triton](../../notes/compile/triton/chapter_plan.md) 从块程序追到线程分工、存储和指令。可对照 [GPU 体系结构](../../notes/hardware/gpu/index.md)。
- [NPU 体系结构](../../notes/hardware/npu/index.md)与 [AscendNPU IR 案例](../../notes/compile/npu-ir/index.md)把片上存储、数据搬运和真实优化联系起来。

[查看八部完整课程](./curriculum.md) · [按课程阅读](../courses/index.md) · [转向 AI Infra](../infra/index.md)
