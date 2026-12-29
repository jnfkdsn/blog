# AI Compiler

把一个模型交给编译器，最后拿到的可能是许多函数、几次库调用和一段负责调度它们的程序。要读懂这样的系统，可以跟着一次调用走进去，也可以亲手构造其中的一小段。

## 跟着模型走一遍

从[技术全景](../../notes/compile/stack.md)认清模型、编译器、运行时与机器各自的工作。再读 [TVM 的第一次执行](../../notes/compile/tvm/01_execution.md)，对照生成的函数和运行时真正发生的调用。

如果调用者还要取出一个中间结果，原来的优化还能做吗？[AI 编译通用原理](../courses/compilation-principles/index.md)从[一层模型](../courses/compilation-principles/layer.md)出发，写出能重复调用的程序，再检查图里记录了哪些用途、遗漏了哪些执行条件。继续读到[同一行分数的浮点计算](../courses/compilation-principles/shift.md)，可以看到一个简单的代数等式怎样影响编译器的判断。把它用到[图改写](../courses/compilation-principles/pattern.md)后，再从[子图的接口](../courses/compilation-principles/boundary.md)追到生成代码里的两遍扫描。把加法换成点积，还可以[亲手安排循环](../courses/compilation-principles/tile-order.md)，从[四份 CPU 程序](../courses/compilation-principles/matrix-paths.md)辨认中间结果的去向。从[一次覆盖](../courses/compilation-principles/in-place.md)追到[设备上最后一个读者](../courses/compilation-principles/task-order.md)，还能看清原来的空间什么时候才可以交给下一批。

把这些手工做过的决定交给[一段能生成 C 函数的编译程序](../courses/compilation-principles/graph-plan.md)。用[两种调用次序](../courses/compilation-principles/version-cache.md)检验多准备一份专版是否值得。随后追到[跨调用的状态](../courses/compilation-principles/state-transition.md)，最后为[一串动态长度的请求](../courses/compilation-principles/delivery-project.md)设计交付方式。

想看一个模型连续调用时输入怎样改变，可以走[从连续生成到程序复用](./paths/shapes.md)这条路线。

## 判断两种张量写法是否等价

[张量代数与计算语义](../courses/tensor-algebra/index.md)从一张测量表讲起。转置后再切片，每个输出来自哪里？同一个位置被三个窗口读到，能否只算一次？可以先看[读取范围与贡献次数](../courses/tensor-algebra/indirect/windows.md)，再试着[证明一次分段计算成立](../courses/tensor-algebra/combine/summary.md)。也可以独立判断[一项减少重复读取的提议](../courses/tensor-algebra/combine/bags.md)。

同一个位置被读多次，[返回系数时要相加](../courses/tensor-algebra/reconstruction/sum.md)，[从有误差的读数推测原值时却可能要平均](../courses/tensor-algebra/reconstruction/fit.md)。两种计算的区别可以一直追到[窗口展开与转置卷积](../courses/tensor-algebra/windows/transpose.md)。

## 自己构造编译器

能读懂函数、赋值、条件和循环，就可以从[传统编译原理](../courses/traditional-compiler/index.md)开始。两个函数都把 7 交给外部，为什么最后返回了两个不同的数？一路读到 SSA，可以继续看[数组视图与别名](../courses/traditional-compiler/storage/views.md)，再到[项目实践](../courses/traditional-compiler/project/first-compiler.md)查一次错译。想让编译器自己构造 SSA，就从这次实践的[最后一条减法](../courses/traditional-compiler/construction/reaching.md)继续，算出支配关系，给变量改名，再[检查结果](../courses/traditional-compiler/construction/verify.md)。

有了一份能运行的 SSA，再让[优化器](../courses/traditional-compiler/optimization/constants.md)改写它。一次删边要怎样[修复 φ](../courses/traditional-compiler/optimization/prune.md)？把比较移出循环[能少做多少次运算](../courses/traditional-compiler/optimization/cost.md)？也可以去 [MLIR](../courses/mlir/index.md) 从一棵树构造两种控制流，再[动手修改它们](../courses/mlir/rewriting/first-pass.md)，用[调用记录和回归测试](../courses/mlir/rewriting/regression.md)检查结果。接着给[整数限幅](../courses/mlir/dialect/clamp.md)定义一种新操作，看看另一个优化怎样[使用它的上界](../courses/mlir/dialect/consumer.md)。

从[一次过程调用](../courses/traditional-compiler/backend/calls.md)接着走，把 SSA 变成机器操作，给活值选择位置，再把[生成的目标文件交给宿主](../courses/traditional-compiler/backend/load.md)。如果函数算错了，可以[沿调用现场查回第一次错误翻译](../courses/traditional-compiler/backend/diagnose.md)。

想把“算出了同样的结果”说得更严谨，可以进入[编程语言与程序语义](../courses/programming-languages/index.md)，从[求值推导](../courses/programming-languages/operational/judgments.md)走到[代换与环境的对应](../courses/programming-languages/functions/readback.md)。接着沿[同一位置上的两次写入](../courses/programming-languages/effects/commute.md)推导交换条件，再看[循环向量化](../courses/traditional-compiler/optimization/vectorization.md)如何处理可能重叠的内存。

## 分析哪些执行可能发生

[程序分析与优化](../courses/program-analysis/index.md)先在[倒计数的循环头](../courses/program-analysis/states/collect.md)收集真正到达的状态，再把[到达定义](../courses/program-analysis/flow/definitions.md)写成方程。用[工作队列](../courses/program-analysis/fixed/worklist.md)求解后，两条路各自都能算出 3，为什么[合流后只剩未知](../courses/program-analysis/paths/correlation.md)？可以用[配套实验](../../../examples/labs/index.md#program-analysis)把三种答案放在一起核查。

[抽象解释](../courses/program-analysis/abstraction/maps.md)进一步研究怎样判断分析结果是否可靠。沿同一个[步长循环](../courses/program-analysis/intervals/loop.md)，可以看到区间为何多算了一个下标，又怎样用[同余](../courses/program-analysis/strides/reduction.md)排除它。最后对照[LLVM 的已知位计算](../courses/program-analysis/machine/products.md)，直接测量规则的精度。

[稀疏传播与全局优化](../courses/program-analysis/sparse/locations.md)回到教学编译器。跟着一条回边重算 φ，再从调用和失败出发[判断分支能否删除](../courses/program-analysis/control/marking.md)。当两路都算过同一表达式，还要找到[合流处能用的定义](../courses/program-analysis/numbering/representatives.md)。

若只有一路算过，[部分冗余消除](../courses/program-analysis/placement/checked.md)要为另一路找到合适的计算位置。到循环里，再区分[每轮都相同的值](../courses/program-analysis/motion/invariants.md)和[按固定步长变化的值](../courses/program-analysis/induction/recurrences.md)。

[指针和别名分析](../courses/program-analysis/locations/objects.md)研究不同的名字能否指向同一份存储。沿 [MemorySSA](../courses/program-analysis/memory-ssa/versions.md) 找到中途可能改写索引表的调用，再判断 [gather 能否复用旧索引](../courses/program-analysis/accesses/gather.md)。

把程序拆成多个函数以后，既要知道[调用究竟改了哪里](../courses/program-analysis/summaries/arguments.md)，又不能[把结果交给另一个调用者](../courses/program-analysis/contexts/returns.md)。沿 [IFDS](../courses/program-analysis/ifds/facts.md) 的推导学会在递归里复用答案，再比较[静态特化](../courses/program-analysis/specialization/clone.md)与[根据剖面选择版本](../courses/program-analysis/specialization/promotion.md)。

只问一次读取，能否[只算与它有关的方程](../courses/program-analysis/demand/closure.md)？程序改动后，[哪些分量的答案仍能保留](../courses/program-analysis/incremental/components.md)？若重算也得不到需要的事实，还可以[给乘法合成更精确的规则](../courses/program-analysis/synthesis/specification.md)，再与 [LLVM 的已知位实现](../courses/program-analysis/synthesis/suffix.md)对照。

最后从 [MLIR 区域合流](../courses/program-analysis/join/mlir.md)与 [Triton 连续分组](../courses/program-analysis/join/groups.md)走到[循环 gather 的检查消除](../courses/program-analysis/gather/observations.md)。改一次写入，追踪哪些指令必须恢复。再研究[更精确的分析能省多少次检查](../courses/program-analysis/research/opportunities.md)，独立[实现并检验一项优化](../courses/program-analysis/research/practice.md)。

## 深入一个系统

- [TVM](../../notes/compile/tvm/index.md) 从模型、张量调度一路走到执行与源码修改。
- [PyTorch Compiler 与 Inductor](../../notes/compile/pytorch-compiler/index.md) 从捕获 Python 程序到循环、内核和内存复用。也可以[对照 TVM 与 PyTorch 的主题](../../notes/compile/compiler_courses_coverage.md)。
- [Triton](../../notes/compile/triton/chapter_plan.md) 从块程序追到线程分工、存储和指令。可对照 [GPU 体系结构](../../notes/hardware/gpu/index.md)。
- [NPU 体系结构](../../notes/hardware/npu/index.md)与 [AscendNPU IR 案例](../../notes/compile/npu-ir/index.md)把片上存储、数据搬运和真实优化联系起来。

[查看八部完整课程](./curriculum.md) · [按课程阅读](../courses/index.md) · [转向 AI Infra](../infra/index.md)
