---
description: 从教材下载独立的课程实验包。运行教学编译器、解码器与编译系统，对照 IR、执行记录和设备测量。
outline: [2, 3]
---

# 实验中心

从下面选一门课复现实验。想自己写编译器，可以从[传统编译的前端](../traditional/workshop/labs/01-project.md#workshop)或[MLIR 的绑定树](../mlir/workshop/labs/01-generation.md)开始。手边没有工具链，也能[对读编译产物](./artifacts.md)，找到优化发生的位置。

**每组命令都从含 `examples` 的目录运行。** 可以解压实验包，也可以克隆[完整仓库](https://github.com/jnfkdsn/blog)。每组标明了起步所需的环境。程序和参考记录随包提供，工具链与外部模型需另行准备。

先查[环境矩阵](https://github.com/jnfkdsn/blog/tree/main/examples/environments)和[版本记录](https://github.com/jnfkdsn/blog/blob/main/examples/environments/RELEASES.md)。下载包内也有这两份说明。比如只想对读 GEMM 的编译产物，在解压目录运行 `python3 examples/environments/check.py --lab gemm` 即可检查起步条件。准备修改内核并重新编译时，再查 `--profile triton`。

## 语言与编译器

<a id="traditional"></a>

### 传统编译原理

[看源程序](../traditional/programs/shadow.toy)。分支里把 7 交给外部函数，为什么最后还能返回 10？先跑树解释器和基本块执行器。要读实现，可以跟着[源码路线](../traditional/README.md)从驱动走到分配器。要自己接手，到[教学编译器项目](../traditional/workshop/labs/01-project.md)接着做 SSA、优化和后端。

想自己实现分析，直接去[从自己的控制流图到 SSA](../traditional/workshop/labs/02-graph.md)。独立包附七张小图。做优化或后端，直接取[SSA、机器指令与独立宿主](../traditional/workshop/labs/03-delivery.md)。下方下载的是随文参考工程。

[下载传统编译原理实验包](https://jnfkdsn.github.io/blog/examples/labs/traditional.zip)

<a id="semantics"></a>

### 编程语言与程序语义

函数定义时有一个 x，调用时又有另一个 x。沿[求值记录](../programming-languages/semantics/results/traces.txt)找到产生 3 的那次代换。换成[闭包解释器](../programming-languages/semantics/core/big.py)，同一个 x 被保存在什么地方？

处理异常时还能读到哪次写入？从含 `examples` 的目录运行 `python3 examples/programming-languages/semantics/effects.py --trace rescue`，逐帧对照[栈展开](../../docs/book/courses/programming-languages/effects/frames.md)。只有显式控制栈解释器输出这条轨迹。再按[第 3–4 章实验](../programming-languages/semantics/README.md)改变一处绑定，对照两种解释器的结束状态、结果、存储和外部事件。

类型检查通过后，程序还能在加法处卡住吗？运行 `python3 examples/programming-languages/semantics/types_lab.py refs`，对照[值限制](../../docs/book/courses/programming-languages/inference/value-restriction.md)两种设置和两份求值记录。把最后一个参数换成 `heap`，逐步核对[分配、写入与存储类型](../../docs/book/courses/programming-languages/safety/state-safety.md)。[第 5–7 章实验](../programming-languages/semantics/README.md)还给出了合一记录和一道语言扩展题。

在第 8 章的[共享计算](../../docs/book/courses/programming-languages/equivalence/refinement.md)中，少一次选择会少掉哪种行为？运行 `python3 examples/programming-languages/semantics/relations.py choices`。把最后一个参数换成 `counter --fault stale`，对照第 9 章的[逐步模拟](../../docs/book/courses/programming-languages/simulation/matching.md)，分清状态关系失效和读数不同分别发生在哪一步。[实验手册](../programming-languages/semantics/README.md)还可以带你寻找最短反例。

最后回到[第 3 章的计数器工厂](../../docs/book/courses/programming-languages/storage/sharing.md)。运行 `python3 examples/programming-languages/semantics/relations.py handles fffgf`，再把最后两个字母交换。对照[三份工厂的存储变化](../../docs/book/courses/programming-languages/simulation/factories.md)，找出哪一次合并让错误的共享暂时没有影响读数。再试试[结课问题　两个独立计数能否共用一格存储](../../docs/book/courses/programming-languages/simulation/factories.md#independent-counters)。

[下载编程语言与程序语义实验包](https://jnfkdsn.github.io/blog/examples/labs/semantics.zip)

<a id="program-analysis"></a>

### 程序分析与优化

在[倒计数的块图](../program-analysis/dataflow/graphs/count.json)上收集状态，追踪一次写入如何沿回边到达循环头。在[求解器](../program-analysis/dataflow/equations.py)里漏掉一次依赖通知，再把最终结果代回方程。最后对照[逐路径与逐块求解](../../docs/book/courses/program-analysis/paths/correlation.md)，判断信息在哪里丢失。

[实验手册](../program-analysis/dataflow/README.md) · [运行记录](../program-analysis/dataflow/results/run.txt) · [独立实践 · 为一次表达式移动查找依据](../../docs/book/courses/program-analysis/paths/practice.md)

第二组保留同一套队列，换成区间与同余。把[看似正确的上界](../program-analysis/abstract/inputs/true.json)交给[检查器](../program-analysis/abstract/checker.py)，再用[实测记录](../program-analysis/abstract/results/loop.txt)找出回边上多出的 13。也可以独立试验形状分区和四位乘法。

[第 6–12 章手册](../program-analysis/abstract/README.md) · [分区记录](../program-analysis/abstract/results/partition.txt) · [已知位与 LLVM](../program-analysis/abstract/results/llvm.txt) · [独立实践 · 为有条件更新的下标构造不变式](../../docs/book/courses/program-analysis/machine/practice.md)

第三组从[教学编译器的源码输入](../traditional/programs/scalar.toy)开始，读出 SSA，追踪回边何时改变一个常量。随后改写图，检查调用、失败和返回，再判断两条路径上的已有结果能不能合并。各组共用一个下载包，请保留解压后的目录结构。

[第 13–17 章手册](../program-analysis/sparse/README.md) · [故障记录](../program-analysis/sparse/results/faults.txt) · [分支消除](../program-analysis/sparse/results/delete.txt) · [值编号](../program-analysis/sparse/results/gvn.txt) · [独立实践 · 在多层合流中复用已有计算](../../docs/book/courses/program-analysis/numbering/practice.md)

在同一张图上比较延迟代码移动与稀疏 PRE，再给循环预头和末次递推各放一次可能失败的计算。比较实际求值次数，也看失败之前已经交付了哪些结果。

[第 18–20 章手册](../program-analysis/placement/README.md) · [稀疏放置记录](../program-analysis/placement/results/sparse.txt) · [跨调用活跃性](../program-analysis/placement/results/live.txt) · [LLVM 后端对照](../program-analysis/placement/results/backend.txt) · [独立实践 · 有失败风险的变换](../../docs/book/courses/program-analysis/induction/practice.md)

第五组从指向集开始。对同一批程序比较包含与合一，再查合流和回边上谁可能改写一次读取。让两个视图共享底层数组，检查复用 [gather 的索引](../../docs/book/courses/program-analysis/accesses/gather.md)时会选中哪一行。

[第 21–26 章手册](../program-analysis/memory/README.md) · [指向与合一](../program-analysis/memory/results/pointers.txt) · [约束换序](../program-analysis/memory/results/order.txt) · [流敏感求解](../program-analysis/memory/results/flow.txt) · [版本查询](../program-analysis/memory/results/memory.txt) · [索引与循环](../program-analysis/memory/results/gather.txt)

[跨过程推理与静态信息的边界](../../docs/book/courses/program-analysis/summaries/effects.md)从调用图走到递归制表。把一次错误返回追到调用栈上，在 LLVM 中核对热目标和回退路径，再比较同一次发号后从头执行与从续点恢复的差别。最后[独立实现一项跨过程访问查询](../../docs/book/courses/program-analysis/specialization/practice.md)。

[第 27–30 章手册](../program-analysis/calls/README.md) · [调用串与返回](../program-analysis/calls/results/contexts.txt) · [IFDS 记录](../program-analysis/calls/results/ifds.txt) · [LLVM 值剖面](../program-analysis/calls/results/pgo.txt) · [去优化](../program-analysis/calls/results/resume.txt)

[按需求解、增量维护与分析精度](../../docs/book/courses/program-analysis/demand/query.md)先对一格内存倒查写者。删掉一条入边后，[某个旧解仍能通过每行检查](../../docs/book/courses/program-analysis/incremental/stale.md)。用整图重算检验两种维护算法，再为四位乘法[生成候选并找出反例](../../docs/book/courses/program-analysis/synthesis/counterexamples.md)。

[第 31–33 章手册](../program-analysis/precision/README.md) · [查询工作量](../program-analysis/precision/results/demand.txt) · [十次编辑](../program-analysis/precision/results/update.txt) · [规则选择](../program-analysis/precision/results/search.txt) · [LLVM 对照](../program-analysis/precision/results/llvm.txt)

[实现一项分析并研究它](../../docs/book/courses/program-analysis/join/paths.md)从低位传播走到[可执行的 SSA 改写](../../docs/book/courses/program-analysis/gather/lowering.md)。只移动一次写入，观察哪些检查须恢复。再为同一份乘法分析更换三种检查，分开统计[确定位数与实际机会](../../docs/book/courses/program-analysis/research/opportunities.md)。

[第 34–36 章手册](../program-analysis/project/README.md) · [MLIR 执行](../program-analysis/project/results/framework.txt) · [Triton 分组](../program-analysis/project/results/axis.txt) · [改写前后](../program-analysis/project/results/optimize.txt) · [差分执行](../program-analysis/project/results/replay.txt) · [精度与收益](../program-analysis/project/results/study.txt) · [结课独立实践](../../docs/book/courses/program-analysis/research/practice.md)

[下载程序分析与优化实验包](https://jnfkdsn.github.io/blog/examples/labs/program-analysis.zip)

<a id="architecture"></a>

### AI 编译器架构与系统设计

[一次请求的系统边界](../compiler-architecture/boundaries/README.md)从两次看起来相同的计算入手，比较舍入和输出共享。用 Python 3.10+ 跑第一步，再对读 PyTorch 捕获的两张图与 TVM 的构建和装载记录。

```sh
cd examples/compiler-architecture/boundaries
python3 observe.py
```

[表示对照](../compiler-architecture/representations/README.md)可以从标准库枚举开始，另有 JAX 的跟踪、PyTorch 的导出与 MLIR 的广播轴实验。

```sh
cd examples/compiler-architecture/representations
python3 axes.py
```

[从图分区、布局选择到 CPU 内核验证](../compiler-architecture/planning/README.md)这一组实验从图搜索开始。还可以修改一次返回边，检查 MLIR 分析何时失效，再从 CPU 调用中找出两块矩阵就够用的原因。

```sh
cd examples/compiler-architecture/planning
python3 choices.py
```

[执行计划、独立装载与失败恢复](../compiler-architecture/execution/README.md)先判断每次读取要找的值是否还在。用 C 客户端重放三种控制程序，再核实失败时留下了什么。

```sh
cd examples/compiler-architecture/execution
python3 plan.py
```

[动态形状与版本发布](../compiler-architecture/versions/README.md)用同一串请求比较编译等待和排队，改变更新时间后再查哪些代码能继续使用。

```sh
cd examples/compiler-architecture/versions
python3 study.py
```

[异构分区、设备调用与异步调度](../compiler-architecture/targets/README.md)先重算分区与资源限制，再对照真实库、设备内核和返回记录。

```sh
cd examples/compiler-architecture/targets
python3 placement.py
```

[循环切换、帧恢复与剖面反馈](../compiler-architecture/feedback/README.md)比较写出前后的两处退出，再把一份旧剖面用在新请求上。

```sh
cd examples/compiler-architecture/feedback
python3 study.py
```

[系统演进与研究](../compiler-architecture/evolution/README.md)用 `python3 rows.py` 检验归一化的读取条件，用 `python3 study.py` 复算八种实现的差距。另可直接运行旧客户端、新库与模型版本迁移实验。

[下载架构课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip)

<a id="minitensor"></a>

### MiniTensor 综合工程

先看[工程总图、七个源码版本与公共回归](../compiler-architecture/minitensor/ARCHITECTURE.md)，或从[手写张量图](../compiler-architecture/minitensor/README.md)出发。用 Python 3.10+ 核对两张图，再用 MLIR 20.1.8 [跟踪一个值如何交给 C 程序](../compiler-architecture/minitensor/LOWERING.md)。准备接手工程时，从[定位一次错误编译](../compiler-architecture/minitensor/practice/README.md)开始。

```sh
cd examples/compiler-architecture/minitensor
python3 check.py
```

[第二阶段的多前端接入](../compiler-architecture/minitensor/FRONTENDS.md)从符号构图走到导出模型与一份共享库。可以接着[独立扩展一种新来源](../compiler-architecture/minitensor/practice/FRONTEND.md)。

[第三阶段的张量语言](../compiler-architecture/minitensor/TENSORS.md)用 `python3 tensors.py` 运行三份构图与解释对照。跟踪一次实际降低后，试着[为新计算扩展语言](../compiler-architecture/minitensor/practice/TENSORS.md)。

[第四阶段的优化与调度](../compiler-architecture/minitensor/OPTIMIZATION.md)用 `python3 schedules.py` 比较原图和选中实现所需的临时空间。编译后核实分配，再尝试[增加一种优化选择](../compiler-architecture/minitensor/practice/OPTIMIZATION.md)。

[第五阶段的动态批量与部署](../compiler-architecture/minitensor/VERSIONS.md)用同一组内核运行直接调用和顺序计划，检查参数更新时旧请求的结果。可以再做[独立版本实践](../compiler-architecture/minitensor/practice/VERSIONS.md)。

[第六阶段的多目标编译](../compiler-architecture/minitensor/TARGETS.md)比较全 CPU、混合与全 GPU 调用，延迟一份下载，再[独立接入新实现](../compiler-architecture/minitensor/practice/TARGETS.md)。

[第七阶段](../compiler-architecture/minitensor/EVOLUTION.md)用 `python3 evolution.py` 查看 RMSNorm 的两步舍入。另用 `python3 residency.py` 推演[设备参数的使用与释放](../compiler-architecture/minitensor/RESIDENCY.md)。实调需要另行构建。最后可以[独立交付一项新需求](../compiler-architecture/minitensor/practice/EVOLUTION.md)。

[下载 MiniTensor 综合工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip)

<a id="mlir"></a>

### MLIR 与多层中间表示

**独立构造编译器**　[实验 1](../mlir/workshop/labs/01-generation.md)将有类型的绑定树交给自己的生成器。[实验 2](../mlir/workshop/labs/02-rewriting.md)给条件赋值写一项 Pass，可以直接从六份分支 IR 开始。继续用[实验 3 的方言](../mlir/workshop/labs/03-dialect.md)表达失败，在[实验 4](../mlir/workshop/labs/04-calls.md)跨函数交付，再用[实验 5 的范围分析](../mlir/workshop/labs/05-analysis.md)省去有证明的检查。

[实验 6](../mlir/workshop/labs/06-views.md)把同一个标量函数放进循环，让两个窗口共享一块存储。[实验 7](../mlir/workshop/labs/07-recognition.md)判断哪些循环可以写成张量计算。[实验 8](../mlir/workshop/labs/08-dispatch.md)编译出一个能依据实参选择实现的 CPU 函数。

[实验 9](../mlir/workshop/labs/09-schedule.md)对照同一计算调度前后的主循环、余块和入口代价。[实验 10](../mlir/workshop/labs/10-evolution.md)把新的语言需求交给旧编译器。只做标量路线可以从实验 5 直接进入实验 10。十项共用[独立下载包](../mlir/workshop/labs/01-generation.md)。

[工程评审示范](../mlir/workshop/REVIEW.md)从两个 Python 表达式追到 x86-64 指令，解释为什么 IR 少了一次计算，机器码却可以完全相同。下方是带完整实现的随书工程。

回到[选择分支](../../docs/book/courses/mlir/representation/region-results.md)。先看[结构化的选择](../mlir/ir-construction/results/choose.mlir)，再看[展开后的控制流](../mlir/ir-construction/results/choose-cf.mlir)。两条路径都能把结果交到出口，交接的位置有何变化？

[下载MLIR 与多层中间表示实验包](https://jnfkdsn.github.io/blog/examples/labs/mlir.zip)

第八章还可以把[同一棵树交给两条生成路径](../../docs/book/courses/mlir/representation/source-to-cpu.md)。包内包含传统编译器前端。重新构建 C++ 工具需完整的 MLIR 开发环境。

第 9–14 章用[同一项改写](../../docs/book/courses/mlir/rewriting/first-pass.md)处理这两种控制流。[标量编译器手册](../mlir/scalar-compiler/README.md)里可以单独改一次规则，再追踪折叠和分析失效。另有[分支合流的独立实践](../../docs/book/courses/mlir/rewriting/practice.md)。

第 15–21 章给[整数限幅](../../docs/book/courses/mlir/dialect/clamp.md)写一份方言定义。对照[实际调用](../mlir/scalar-compiler/dialect/results/comparisons.txt)，检查[外部模型](../../docs/book/courses/mlir/dialect/consumer.md)怎样影响比较结果。[方言实验手册](../mlir/scalar-compiler/dialect/README.md)还包括变长组、区域、形状和三种规则。[独立实践](../../docs/book/courses/mlir/dialect/practice.md)换用带备用值的选择。

第 22–26 章从[两条路径上的限幅](../../docs/book/courses/mlir/analysis/proof.md)证明一次比较可以删。按[分析与变换手册](../mlir/scalar-compiler/analysis/README.md)追踪回边和调用，查看[修改上界前后的记录](../mlir/scalar-compiler/analysis/results/edit.txt)，再独立完成[下标检查](../../docs/book/courses/mlir/analysis/practice.md)。

第 27–34 章把[源文件](../../docs/book/courses/mlir/conversion/front.md)编成两份可调用的代码。先独立[扩展带实参的条件跳转](../../docs/book/courses/mlir/conversion/edges.md#条件跳转的独立实现练习)。再沿[转换与交付手册](../mlir/scalar-compiler/conversion/README.md)检查一对多传值、回退和外部调用，用[两份返回相同的记录](../mlir/scalar-compiler/conversion/results/execution.txt)找出错误，再试着[同时交付审计值](../../docs/book/courses/mlir/conversion/practice.md)。

第 35–37 章的[张量工程](../mlir/tensor-compiler/structured/README.md)可以单独开始。从[矩阵乘法的一次归约](../../docs/book/courses/mlir/structured/matmul.md)读出初值，沿[两种返回约定](../../docs/book/courses/mlir/structured/contract.md)检查生成的函数。再独立[扩展偏置的形状约定](../../docs/book/courses/mlir/structured/practice.md)。

第 38–44 章的[可调用基线](../mlir/tensor-compiler/buffers/README.md)继续编译相同的两个函数。可以从[为什么要复制两次](../../docs/book/courses/mlir/buffers/copies.md)开始，也可以先实调一份[带间距的输入](../../docs/book/courses/mlir/buffers/host.md)，再去看[自定义操作的缓冲化模型](../../docs/book/courses/mlir/buffers/interface.md)。最后独立把[结果写进调用者的窗口](../../docs/book/courses/mlir/buffers/practice.md)。

第 45–50 章的[结构化调度与依赖](../mlir/tensor-compiler/scheduling/README.md)沿用同一份调用者。先复现[覆盖完整却读早了一步的分块](../../docs/book/courses/mlir/scheduling/blocking.md)，再为已有操作[实现分块接口](../../docs/book/courses/mlir/scheduling/model.md)，用[调度扩展](../../docs/book/courses/mlir/scheduling/extension.md)比较两条生成路径。最后独立[为多出口程序选择调度](../../docs/book/courses/mlir/scheduling/practice.md)。

第 51–53 章的[向量语义与目标选择](../mlir/tensor-compiler/vectors/README.md)将[带掩码的收缩](../../docs/book/courses/mlir/vectors/selection.md)接回原矩阵调用者。另用同一段逐项计算[区分显式和自动向量化](../../docs/book/courses/mlir/vectors/controls.md)，比较[四版原生调用](../../docs/book/courses/mlir/vectors/measure.md)，再独立[处理三点求和的边界](../../docs/book/courses/mlir/vectors/practice.md)。

第 54–58 章的[设备实验](../mlir/tensor-compiler/device/README.md)分开提供[无需设备的模型](../mlir/tensor-compiler/device/models.py)、[实际装载与启动](../../docs/book/courses/mlir/device/probe.md)和[矩阵块的分层预算](../../docs/book/courses/mlir/device/capacity.md)。最后独立改变[记录边界与设备接口](../../docs/book/courses/mlir/device/practice.md)。

第 59–62 章的[工具实验](../mlir/tools/README.md)从[三条管线的错算差别](../../docs/book/courses/mlir/tools/reduction.md)出发，用三种语言编辑 IR，在[新旧工具间交换文件](../../docs/book/courses/mlir/tools/compatibility.md)，给同一个宿主加载插件和动态定义。最后独立[接手一份丢失单位的制品](../../docs/book/courses/mlir/tools/practice.md)。

第 63–65 章的[领域实验](../mlir/domains/README.md)里可以单独核对[广播轴的交换](../../docs/book/courses/mlir/domains/exchange.md)、[量化加法的舍入](../../docs/book/courses/mlir/domains/integer.md)和[稀疏结果的装配](../../docs/book/courses/mlir/domains/assembly.md)。最后为[两种采样协议](../../docs/book/courses/mlir/domains/practice.md)独立实现接收端。

第 66–69 章的[研究实验](../mlir/research/README.md)可以先在本机[复算反例](../../docs/book/courses/mlir/research/bounds.md)和[布局选择的计时](../../docs/book/courses/mlir/research/experiment.md)，再分别重建 MLIR 程序、验证条件和设备代码。独立项目从[音频窗口的两种调用者](../../docs/book/courses/mlir/research/windows.md)出发。

第 70–72 章的[算子实验](../mlir/kernels/README.md)提供三组可以分别运行的对照。独立实践任选[变长行 Softmax](../../docs/book/courses/mlir/kernels/softmax-lab.md)、[矩阵乘法的列尾](../../docs/book/courses/mlir/kernels/panel-lab.md)或[Attention 的区间概率](../../docs/book/courses/mlir/kernels/attention-lab.md)。可以先复算记录，再构建 CPU 共享库。

## 模型与执行

<a id="principles"></a>

### AI 编译通用原理

用同一份[生成程序](../../docs/book/courses/compilation-principles/generate.md)给两批文章打分，再让模型多交出一张表。试着在[图上](../../docs/book/courses/compilation-principles/values.md)找全它的用途。最后换一种批量，让一张[跟踪得到的图](../../docs/book/courses/compilation-principles/guards.md)正常运行却算错结果。

第 4–7 章从[一行分数](../../docs/book/courses/compilation-principles/row-maximum.md)出发。换一组输入，让一个[看似多余的加法](../../docs/book/courses/compilation-principles/shift.md)改变结果，再给编译器足够的条件，让它[安全地省去这一步](../../docs/book/courses/compilation-principles/prove-shift.md)。

第 8–9 章在 [FX 图中替换差值](../../docs/book/courses/compilation-principles/fx-rewrite.md)，给[一组计算安排调用次序](../../docs/book/courses/compilation-principles/contraction.md)，再从[生成的 CPU 循环](../../docs/book/courses/compilation-principles/fused-loops.md)查出一格分数求了几遍。用[第三组手册](../compilation-principles/transform/README.md)里的旁路任务检验自己的方案。

第 10–12 章从[一个点积](../../docs/book/courses/compilation-principles/reduction-loop.md)生成两套循环。拆开归约，观察[两次更新怎样互相覆盖](../../docs/book/courses/compilation-principles/parallel-updates.md)，再用[第四组实验](../compilation-principles/schedules/README.md)比较逐格重算和按组重算。在[实际程序](../../docs/book/courses/compilation-principles/matrix-paths.md)里找出点积何时写成一张表。

第 13–15 章让[两个视图](../../docs/book/courses/compilation-principles/addresses.md)指向同一格，再从[生成的 IR](../../docs/book/courses/compilation-principles/bufferization.md)辨认哪次读取迫使编译器留下旧表。用[第五组实验](../compilation-principles/storage/README.md)重放几种复制与覆盖次序，对照[两次 GPU 调用](../../docs/book/courses/compilation-principles/cuda-events.md)。

第 16–17 章的[第六组实验](../compilation-principles/versions/README.md)从[六次 PyTorch 调用](../../docs/book/courses/compilation-principles/version-trace.md)读出重编译的条件，再从 FX 图生成自己的 C 函数。用同一批数据检验两种实现，跟着[最后一列的机器指令](../../docs/book/courses/compilation-principles/machine-loop.md)核对源码中的加法究竟做了几次。选做[让编译器交付行最大值](../../docs/book/courses/compilation-principles/materialize.md#compile-peak)，把原来被拒绝的一张图接到实际调用。

第 18 章在[权重更新](../../docs/book/courses/compilation-principles/weights.md)后同时检查两次预测。再试试[第七组手册](../compilation-principles/state/README.md)里的连续训练与随机重算，定位第一次观察出差异的位置。

第 19 章从[一列标记](../../docs/book/courses/compilation-principles/stable-selection.md)推到两条 GPU 调用路径。再从[第八组手册](../compilation-principles/selection/README.md)进入[结课实践](../../docs/book/courses/compilation-principles/delivery-project.md)，为会保留旧记录的调用者设计实现。

[独立实践](../compilation-principles/labs/practice.md)按题目列出要交付的程序、证明和对照记录。也可以先复现课上的实验。下面的 ZIP 收有八组实验，解压后从 `principles/` 目录运行命令，各组的第一步只需 Python 标准库。

[下载AI 编译通用原理实验包](https://jnfkdsn.github.io/blog/examples/labs/principles.zip)

<a id="tensor-algebra"></a>

### 张量代数与计算语义

在[坐标与归约实验](../tensor-algebra/coordinates/README.md)里，先用坐标替换读数，找出一段在常量表上看不出问题的[切片](../../docs/book/courses/tensor-algebra/reindex/compose.md)。再核对三个窗口的[读取记录](../tensor-algebra/coordinates/results/bounds.txt)。四个不同的位置怎样提供了八次取值？换成[分段求和和日志拼接](../../docs/book/courses/tensor-algebra/combine/regroup.md)，检查同样的分组在什么时候会改变结果。

三个主实验只用 Python 标准库。可选的 [PyTorch CPU 对照](../tensor-algebra/coordinates/results/library.txt)还会逐步核对单精度差分。独立实践[分袋加权求和中的重复读取能否合并](../../docs/book/courses/tensor-algebra/combine/bags.md)配有输入文件，由你决定如何规定接口、证明或反驳改写。

在[线性映射与重建实验](../tensor-algebra/reconstruction/README.md)中，给出同样的三个数，分别做[观察的拉回和读数的拟合](../tensor-algebra/reconstruction/results/readings.txt)。再用标准库追踪信号穿过窗口的每一格，对比[两种二维滤波](../../docs/book/courses/tensor-algebra/windows/separable.md)的实际乘法次数。可选的 [PyTorch 对照](../tensor-algebra/reconstruction/results/library.txt)把窗口累加、转置卷积与自动微分的数值放在一起核对。[混合测量的伴随与最小二乘重建](../../docs/book/courses/tensor-algebra/reconstruction/measurement.md)请你换一台无法直接按原像分组的仪器，独立检验两种返回规则。

在[张量积与分解实验](../tensor-algebra/products/README.md)里，把同一个小矩阵分别按行、按列展开，弄清六个单位表怎样决定整份变换。再比较[两种复数乘法](../../docs/book/courses/tensor-algebra/rank/bilinear.md)的精确值和单精度结果。独立实践[一次矩阵展开能证明张量的秩吗](../../docs/book/courses/tensor-algebra/rank/certificate.md)要求同时给出分解与排除更短方案的理由。

[指标与收缩实验](../tensor-algebra/contractions/README.md)提供一个小型指标解释器。对照 [Python 的十二项乘积](../tensor-algebra/contractions/results/terms.txt)和[手写的 Linalg 操作](../tensor-algebra/contractions/contraction.mlir)，检查每格结果从哪里取到初值。可选的 PyTorch CPU 程序还会核对三份输入各自的伴随。再用标准库从[代价表恢复矩阵链](../../docs/book/courses/tensor-algebra/eliminate/chain.md)，对照[两组稀疏输入](../../docs/book/courses/tensor-algebra/eliminate/estimate.md)判断何时应该改变计算次序。

[路径与图信号实验](../tensor-algebra/algebras/README.md)先问[恰好两步](../../docs/book/courses/tensor-algebra/semiring/powers.md)能到哪里，再追踪[图上的差分](../../docs/book/courses/tensor-algebra/signals/differences.md)。[稀疏计算实践](../../docs/book/courses/tensor-algebra/support/practice.md)请你选择半环和输入分布，审查跳过与合并记录的条件。在[结课实践](../../docs/book/courses/tensor-algebra/signals/project.md)中独立实现多通道时延相关、伴随和一项改写，配有[固定输入和验收程序](../tensor-algebra/algebras/check_project.py)。

[下载张量代数与计算语义实验包](https://jnfkdsn.github.io/blog/examples/labs/tensor-algebra.zip)

<a id="workloads"></a>

### AI 模型与工作负载分析

[跟踪同一条请求](../../docs/book/courses/workloads/decoder/generation.md)。程序先复用缓存，再把整个前缀从头算一遍。比较两种算法在新增位置的分数和每一层留下的键值。

[下载AI 模型与工作负载分析实验包](https://jnfkdsn.github.io/blog/examples/labs/workloads.zip)

<a id="language-models"></a>

### Transformer 与现代语言模型

[从八条短报开始](../../docs/book/courses/language-models/index.md)。把「以下雨开头」和「恰好写出下雨」分开统计，找出决定后一个概率的结束符。

[下载Transformer 与现代语言模型实验包](https://jnfkdsn.github.io/blog/examples/labs/language-models.zip)

可以从第 1 章起准备一份[自己的解码器工程](../../docs/book/courses/language-models/checkpoint/project.md)，在 CPU 上训练、保存、重载自己的权重，比较每行分数、缓存和梯度。想做一次小研究，可从[第 9 章的三条异常](../../docs/book/courses/language-models/transformer/retrieval.md)开始，先记录猜想再做联合干预。

继续做模型实验时，保留整个解压目录。[两字任务](../language-models/generation/README.md)和上面的工作负载共用一份小模型定义，训练输入和权重各自独立。用 PyTorch 在 CPU 上运行 `examples/language-models/checkpoint/groups.py`，还能检查[查询头如何共享键值](../language-models/checkpoint/results/groups.txt)。到 [Qwen 权重对照](../language-models/checkpoint/README.md)再按需下载模型。

[第 19–23 章的七个程序](../language-models/history/README.md)可以改变两层注意力的窗口、按可见输入分解预测损失、比较 MLA 的两种算法，或追踪索引器和分组压缩器。只有 DeepSeek-V2-Lite 首层复算需要另取权重。

[第 24–29 章的递推实验](../language-models/recurrence/README.md)在 CPU 上求最小状态维度，生成 S4 卷积核，比较线性记忆的在线写入和全局拟合，再验证 Mamba-2 与分块 Delta 更新。[四种历史表示](../../docs/book/courses/language-models/recurrence/records.md)使用同一批写入，先算读取误差下界，再拟合读出层。对 [Qwen3.5 的 256 条输入](../../docs/book/courses/language-models/recurrence/cities.md)，只用 Python 就能重算成对胜出次数。要重做前向、追加和分叉，再按[实验环境](../environments/README.md)准备外部权重。

[第 30–33 章的混合专家与条件记忆实验](../language-models/experts/README.md)可以联合训练路由器和专家、改变容量、检查查表冲突与门值。可另取 Qwen3.6 或 Nemotron 3 Super 的局部权重，沿位置追踪地名变化怎样传到路由器，再单独替换一份递推状态。

[第 34–35 章的残差实验](../language-models/depth/README.md)检查双随机约束、两阶段层间注意力和 DeepSeek 的局部权重。[第 36–37 章](../language-models/prediction/README.md)用同一份短报训练串接预测和双向去噪，比较两种恢复顺序与旧缓存的影响。

[第 38–40 章的多模态实验](../language-models/multimodal/README.md)从图像坐标、声音分帧和播放队列开始。可选用真实权重观察图文问答的梯度，检查 Qwen3-Omni 的卷积边界和分块解码后的采样点。

[第 41–42 章的完整模型与状态恢复](../language-models/deepseek/README.md)在 CPU 上运行 40 层窄模型，检查跨层共享、分支恢复和单窗口重放。可另取真实检查点中的六段参数，检验第 20 层的投影次序。

[第 43–45 章的架构研究实验](../language-models/research/README.md)用标准库拟合两种语料的缩放曲线。用 CPU 重训局部和全局注意力模型，再核对一份陌生配置的参数与 KV 来源。分块对照无需下载完整权重。

<a id="inference"></a>

### 大模型推理原理

[对着四次前向读请求](../../docs/book/courses/inference-systems/requests/progress.md)。先用标准库读取真实记录，改变停止条件。继续运行两层模型，检查计分、续写和取消。按[手册](../inference-systems/README.md)选择真实权重、GPU 显存实验或 vLLM 记录。

[推理性能模型](../../docs/book/courses/inference-systems/performance/work.md)沿用同一个包。从六行记录复算 FLOPs，读取 Qwen3 的 GPU 实测，改变批量、历史长度和页长。只重算表格时无需下载权重。

[分页存储与跨请求共享](../../docs/book/courses/inference-systems/pages/allocation.md)可以先用 `python3 page_query.py` 复算真实查询，再用 `python3 pages.py` 迁移物理页、比较前缀和缓存策略。选做 GPU 实验会在同一份 Qwen3 权重上切换连续、收集与直接分页三条路径。

[自己实现页池](../../docs/book/courses/inference-systems/pages/pool.md)时，用 `python3 storage.py private --input` 取操作序列。加入分支、撤销与读者后，再核对[临时页峰值](../../docs/book/courses/inference-systems/pages/ownership.md)。用 `python3 decisions.py progress` 还能复现[每轮都有计算的活锁](../../docs/book/courses/inference-systems/schedule/engine.md)。

[连续批处理与抢占恢复](../../docs/book/courses/inference-systems/schedule/engine.md)使用同一个调度循环。先运行 `python3 run.py schedule` 手排五页，再用 `python3 observe.py results/rebuild.json` 核对实际交付。GPU 入口 `serve.py` 接收文本，`bench.py` 在可控到达和公开负载下测量页池压力。

[在线调度与策略比较](../../docs/book/courses/inference-systems/online/reschedule.md)同样使用推理实验包。先用标准库运行 `python3 online_lab.py` 核对服务计量，`python3 expert_cost.py` 分析首层路由。用 `python3 compare.py predict` 独立排程，`python3 intervals.py` 比较同一请求的输出间隔。另在 CPU PyTorch 环境中运行 `python3 layered.py` 验证按层执行。

[长历史的存储与读取](../../docs/book/courses/inference-systems/state/error.md)可用 `python3 state/read.py` 对照 48 个查询头与 12 条长文的记录。用 `python3 state/latent.py` 逐头验证 MLA 的两条路径，检查新旧两段结果的归一化。另有[分组打包、选页与真实权重采集](../inference-systems/state/README.md)。

[混合模型的历史恢复](../../docs/book/courses/inference-systems/recovery/targets.md)可以先用标准库运行 `python3 recovery/boundaries.py` 和 `python3 recovery/snapshots.py`，再从[快照实验](../inference-systems/recovery/README.md)对照 Qwen3.5 的逐层输出与重放计时。

[异步执行与正确性](../../docs/book/courses/inference-systems/inflight/dependencies.md)用 `python3 inflight/ledger.py` 检查页的交接，`python3 inflight/replay.py` 复算批次对照。用 CPU 运行 `python3 inflight/window.py` 让两批工作反序完成，再查[逐行结果与 GPU 实验](../inference-systems/inflight/README.md)。

[采样、搜索与结构化生成](../../docs/book/courses/inference-systems/decoding/filters.md)可以在 CPU 上复算四条真实生成路径、检验词元掩码，再把束搜索的父行接回两层分页模型。见[实验说明](../inference-systems/decoding/README.md)。

[投机解码](../../docs/book/courses/inference-systems/speculation/overlap.md)用 `python3 speculation/laws.py` 验证序列分布，用 `python3 speculation/timing.py` 重建双模型逐轮输出。另有[分页回退、树形注意力、异构分词与验证预算](../inference-systems/speculation/README.md)。

[多次采样与推理预算](../../docs/book/courses/inference-systems/quality/hit.md)保留各题的数字分数、两道题的完整搜索树和按时交付记录。运行 `python3 quality/coverage.py` 重建候选，`python3 quality/allocation.py` 比较交付结果。[实验说明](../inference-systems/quality/README.md)还提供 CPU 上的工具等待和缓存恢复。

[跨模型的推理分析](../../docs/book/courses/inference-systems/transfer/case.md)从两份配置起步。`python3 transfer/forecast.py` 只显示题面，`--short` 提供短批计时，`--reveal` 检验预测。[实验说明](../inference-systems/transfer/README.md)还提供批量嵌入、视觉缓存与去噪的独立入口。

[结课独立研究](../inference-systems/research/practice.md)提供[验证行与页预算](../../docs/book/courses/inference-systems/speculation/joint.md)、[完整序列概率](../../docs/book/courses/inference-systems/quality/drift.md)和生成长度影响其他请求的实验。可以自选研究问题，用[配对检查程序](../inference-systems/research/README.md)核对新负载下的观测。

[下载大模型推理原理实验包](https://jnfkdsn.github.io/blog/examples/labs/inference.zip)

<a id="inference-rows"></a>

### 自己写混批取行程序

[只拿一轮的输入](../inference-systems/workshop/README.md)，交回每一行的请求身份、位置、预测目标和续写来源。独立包只含题目、输入、空入口和检查器。通过后可以把自己的程序接回上面的参考工程。

[下载独立实践 · 混批取行实验包](https://jnfkdsn.github.io/blog/examples/labs/inference-rows.zip)

<a id="inference-kernels"></a>

### 大模型推理算子与 GPU 优化

[从一层注意力开始](../../docs/book/courses/inference-kernels/gpu/trace.md)，只用标准库就可以读时间线、按指令枚举扇区和复算两次计时。使用 GPU 时，在同一组变长输入上运行 CUDA 与 Triton 归约，核对生成指令和资源限制。[逐行平方和实践](../../docs/book/courses/inference-kernels/gpu/practice.md)提供尾部和错位检查器。进入 `projection` 目录，用 `python3 read.py` 找出 [Qwen3 的七次投影](../../docs/book/courses/inference-kernels/matrix/projections.md)，再做分块、矩阵指令和融合实验。第二项实践是[为跨页请求实现按需词元计分](../../docs/book/courses/inference-kernels/fusion/practice.md)。用 `python3 attention/read.py` 复算[分块前向](../../docs/book/courses/inference-kernels/attention/forward.md)、[分段选择](../../docs/book/courses/inference-kernels/decoding/heldout.md)和分页计划，再试[共享前缀与滑窗追加](../../docs/book/courses/inference-kernels/decoding/practice.md)。到 `history` 目录用 `python3 plan.py` 和 `python3 read.py`，从 [FlashMLA 的分区](../../docs/book/courses/inference-kernels/history/schedule.md)复算到[稀疏内核的指令数](../../docs/book/courses/inference-kernels/history/tiles.md)。用 `python3 rolling.py` 观察半组丢失后哪一行才会不同，再为[分支续写设计可回退的状态](../../docs/book/courses/inference-kernels/history/practice.md)。进入 `scan` 目录，用 `python3 tree.py` 和 `python3 read.py` 复算[跨块扫描](../../docs/book/courses/inference-kernels/scan/hierarchy.md)、[分块前向](../../docs/book/courses/inference-kernels/scan/fla.md)和[中断恢复](../../docs/book/courses/inference-kernels/scan/resume.md)，再做[有限空间的执行实验](../../docs/book/courses/inference-kernels/scan/practice.md)。

进入 `moe` 目录，运行 `python3 route.py` 和 `python3 read.py` 复算[专家分派](../../docs/book/courses/inference-kernels/moe/routes.md)、[实际矩阵指令](../../docs/book/courses/inference-kernels/moe/counters.md)与 [vLLM 专家调用](../../docs/book/courses/inference-kernels/moe/qwen.md)。看过完整轨迹，再为[分批到达的输入](../../docs/book/courses/inference-kernels/moe/practice.md)设计自己的执行路径。

在 `precision` 目录运行 `python3 formats.py` 和 `python3 read.py`，检查 [Marlin 的解包](../../docs/book/courses/inference-kernels/precision/marlin.md)、[两位历史的读取时间](../../docs/book/courses/inference-kernels/precision/decode.md)和 [Qwen3 的逐层对照](../../docs/book/courses/inference-kernels/precision/layer.md)。试着[在存储预算内选择精度](../../docs/book/courses/inference-kernels/precision/practice.md)。

在 `capstone` 运行 `python3 forecast.py` 和 `python3 read.py`，复算[批次变化](../../docs/book/courses/inference-kernels/capstone/batch.md)、[显存带宽估计](../../docs/book/courses/inference-kernels/capstone/model.md)和 [28 层的配对计时](../../docs/book/courses/inference-kernels/capstone/delivery.md)。最后[独立检验一次算子替换](../../docs/book/courses/inference-kernels/capstone/practice.md)。

[下载大模型推理算子与 GPU 优化实验包](https://jnfkdsn.github.io/blog/examples/labs/inference-kernels.zip)

<a id="inference-optimization"></a>

### 推理图编译与运行时执行

从[相邻两轮的真实请求](../../docs/book/courses/inference-optimization/entry/rows.md)开始，运行 `python3 read.py` 从设备描述符恢复输入行与写入位置。用 `python3 read.py state` 比较[取错行和写错历史](../../docs/book/courses/inference-optimization/entry/observable.md)，用 `python3 read.py trace` 从[主机标记查到内核、事件和复制](../../docs/book/courses/inference-optimization/entry/launch.md)。只需 Python 标准库。也可以在另一组请求上[独立检查提前执行的条件](../../docs/book/courses/inference-optimization/entry/practice.md)。

运行 `python3 capture/report.py 4 --fx` 查阅[词表投影的捕获图](../../docs/book/courses/inference-optimization/capture/fx.md)。章号换成 5、6、7，可以查看[断图与同步](../../docs/book/courses/inference-optimization/capture/sync.md)、[动态形状](../../docs/book/courses/inference-optimization/capture/tiles.md)和[缓存写回](../../docs/book/courses/inference-optimization/capture/mutation.md)。同样只用标准库。另有[独立实践](../../docs/book/courses/inference-optimization/capture/practice.md)和可选的重新采集命令。

运行 `python3 partition/report.py 9 --code` 查阅[调度和生成代码](../../docs/book/courses/inference-optimization/partition/lowering.md)。章号可选 8–12，记录包括[八种切法](../../docs/book/courses/inference-optimization/partition/calibrate.md)、[实现选择](../../docs/book/courses/inference-optimization/partition/selection.md)、[五进程冷启动](../../docs/book/courses/inference-optimization/partition/cold.md)和[七条与八条的配对时间](../../docs/book/courses/inference-optimization/partition/padding.md)，均可用标准库复核。独立实践是[为混合长度的批次选择常驻程序](../../docs/book/courses/inference-optimization/partition/practice.md)。

运行 `python3 graphs/report.py 13` 复算[分页任务与归并范围](../../docs/book/courses/inference-optimization/graphs/metadata.md)。换成 14、15、16 可以对照[图实例的八次读数](../../docs/book/courses/inference-optimization/graphs/binding.md)、[两次采集的重放收益](../../docs/book/courses/inference-optimization/graphs/payoff.md)和[图池快照](../../docs/book/courses/inference-optimization/graphs/pools.md)。[独立实践四](../../docs/book/courses/inference-optimization/graphs/practice.md)要求为变长请求安排重放区域和结果缓冲。

`python3 inflight/ordering.py` 枚举双缓冲的跨流次序。`python3 inflight/report.py 17` 复算[传输重叠](../../docs/book/courses/inference-optimization/inflight/overlap.md)，换成 18、19、20 可查混批、验证树和动态状态。[独立实践五](../../docs/book/courses/inference-optimization/inflight/practice.md)要求在下一批已经就绪时处理尚未完成的回传与历史收拢。

`python3 deploy/report.py 23` 核对 vLLM 的两轮执行。21、22、24 分别检查部署、异构与前缀复用，`python3 deploy/report.py service` 从实际到达记录复算用户等待。[独立实践六](../../docs/book/courses/inference-optimization/deploy/practice.md)提供两份未讲解的执行记录。

[下载推理图编译与运行时执行实验包](https://jnfkdsn.github.io/blog/examples/labs/inference-optimization.zip)

<a id="vllm"></a>

### vLLM 推理引擎与编译实现

从[一次生成的两次前向](../../docs/book/courses/vllm/entry/decode.md)开始。`python3 read.py` 用 Python 标准库核对输入、选词和前端返回。`python3 read.py 2 --delta-mib 18` 复算[预热后的物理映射](../../docs/book/courses/vllm/entry/sizing.md)，`python3 read.py 3` 比较[四次分批](../../docs/book/courses/vllm/entry/advance.md)，`python3 read.py 4` 追踪[撤销与重试](../../docs/book/courses/vllm/entry/abort.md)。[独立实践一](../../docs/book/courses/vllm/entry/practice.md)使用另两次请求。

`python3 schedule/read.py 5` 比较[两种行数预算](../../docs/book/courses/vllm/schedule/chunk.md)，第 6、7 章跟踪[页引用与前缀](../../docs/book/courses/vllm/schedule/pool.md)。`python3 schedule/read.py 8` 复算[提示计分](../../docs/book/courses/vllm/schedule/projection.md)，`python3 schedule/read.py 9 --case pressure --detail` 检查一次[抢占后的申请](../../docs/book/courses/vllm/schedule/resume.md)。[独立实践二](../../docs/book/courses/vllm/schedule/practice.md)另给一组请求，可以只读记录。

用 `python3 runner/read.py 10` 从[状态槽](../../docs/book/courses/vllm/runner/state.md)恢复每一行，`python3 runner/read.py 12` 核对[首层与词表](../../docs/book/courses/vllm/runner/head.md)，`python3 runner/read.py 13` 比较两套[注意力后端](../../docs/book/courses/vllm/runner/plan.md)。最后按[采样记录](../../docs/book/courses/vllm/runner/prob.md)回查分数，`python3 runner/read.py 15` 追到[首次差异](../../docs/book/courses/vllm/runner/isolate.md)。[独立实践三](../../docs/book/courses/vllm/runner/practice.md)另给未解读的混批。

用 `python3 overlap/read.py 16 --case duo --detail` 复原[两条请求的状态](../../docs/book/courses/vllm/overlap/owners.md)。第 17–19 章分别运行 `python3 overlap/read.py 17`、`18`、`19`，核对[采样等待](../../docs/book/courses/vllm/overlap/grammar.md)、[抢占后的迟到结果](../../docs/book/courses/vllm/overlap/pressure.md)与[异常传播](../../docs/book/courses/vllm/overlap/failure.md)。[独立实践四](../../docs/book/courses/vllm/overlap/practice.md)需要在独立工作副本中修改一处行为并写回归测试。

第 20–25 章从 `python3 compile/read.py 20` 开始，用 `python3 compile/read.py all` 复核[主干分段](../../docs/book/courses/vllm/compile/split.md)、[融合内核](../../docs/book/courses/vllm/compile/kernel.md)、[重启复用](../../docs/book/courses/vllm/compile/reload.md)、[同批换规格](../../docs/book/courses/vllm/compile/padding.md)和[历史验证](../../docs/book/courses/vllm/compile/successor.md)。[独立实践五](../../docs/book/courses/vllm/compile/practice.md)自行选择一项编译或分派改动。

第 26–27 章用 `python3 hybrid/read.py 26` 核对 Qwen3.5-2B 的[混合页池](../../docs/book/courses/vllm/hybrid/groups.md)。用 `python3 hybrid/read.py 27` 复查[最长共同前缀](../../docs/book/courses/vllm/hybrid/search.md)、[缺失快照](../../docs/book/courses/vllm/hybrid/junction.md)与[恢复后的分数](../../docs/book/courses/vllm/hybrid/compare.md)。[独立实践六](../../docs/book/courses/vllm/hybrid/practice.md)自行选择快照保留策略。

第 28–30 章的 `python3 generation/read.py 28` 复查[语法掩码](../../docs/book/courses/vllm/generation/rows.md)。用 `python3 generation/read.py 29` 核对[草稿验证](../../docs/book/courses/vllm/generation/verify.md)、[随机拒绝采样](../../docs/book/courses/vllm/generation/residual.md)、[双模型换序](../../docs/book/courses/vllm/generation/learned.md)与[验证预算](../../docs/book/courses/vllm/generation/budget.md)。用 `python3 generation/read.py 30 --detail` 追踪[中途停止](../../docs/book/courses/vllm/generation/stop.md)和[后继命中](../../docs/book/courses/vllm/generation/publish.md)。[独立实践七](../../docs/book/courses/vllm/generation/practice.md)自行选择一组约束检验提前验证的影响。

第 31–32 章用 `python3 regression/read.py 31` 从[分派修复](../../docs/book/courses/vllm/regression/history.md)追到[同名重试](../../docs/book/courses/vllm/regression/reuse.md)。`python3 regression/read.py 32` 对照[计时与设备提交](../../docs/book/courses/vllm/regression/timeline.md)、[显存与准入](../../docs/book/courses/vllm/regression/pressure.md)和[流式交付](../../docs/book/courses/vllm/regression/service.md)。[独立实践八](../../docs/book/courses/vllm/regression/practice.md)自行选择一项引擎改动和未见负载。

第 33–37 章在 `examples/vllm` 运行 `python3 extensions/read.py all`，从[装载与错序](../../docs/book/courses/vllm/extensions/compare.md)走到[分块打分](../../docs/book/courses/vllm/extensions/cursor.md)、[图片特征与前缀](../../docs/book/courses/vllm/extensions/caches.md)、[适配器切换](../../docs/book/courses/vllm/extensions/resident.md)和[四位权重验证](../../docs/book/courses/vllm/extensions/fidelity.md)。[独立实践九](../../docs/book/courses/vllm/extensions/practice.md)为一项新模型扩展设计验收。

有单卡环境时，按包内说明安装 vLLM 0.36.0，用自己的合成提示采集。下载包包含程序和事件记录，不含模型权重。

[下载vLLM 推理引擎与编译实现实验包](https://jnfkdsn.github.io/blog/examples/labs/vllm.zip)

<a id="distributed-inference"></a>

### 分布式推理系统

在 `examples/distributed-inference` 运行 `python3 read.py`，沿[两进程的四次选词](../../docs/book/courses/distributed-inference/replica/feedback.md)核对 Qwen3 每轮的输入和反馈。`python3 read.py heads --layer 0` 检查[首选未变时的缓存错误](../../docs/book/courses/distributed-inference/replica/audit.md)，`python3 capacity.py` 复算[四卡容量](../../docs/book/courses/distributed-inference/replica/choices.md)。

[工程说明](../distributed-inference/README.md)列出可选的 CPU 环境。`python layouts.py` 核对分片、复制与部分和。`python run.py --out runs/first` 在两个进程中生成并与独算比较。小模型无需额外权重，完整模型使用本地 Qwen3-0.6B。

从第 6 章起，用 `python3 collectives/read.py` 回读[四进程环形归约](../../docs/book/courses/distributed-inference/collectives/ring.md)、[单卡重叠计时](../../docs/book/courses/distributed-inference/collectives/overlap.md)和[两组调用次序](../../docs/book/courses/distributed-inference/collectives/deadline.md)。用 `python collectives/experiment.py all --out runs/exchange` 在本机回环上运行通信实验。

从第 11 章起，用 `python3 decode/read.py` 检查[两级流水的真实反馈](../../docs/book/courses/distributed-inference/decode/stages.md)和[错误历史的下一轮读取](../../docs/book/courses/distributed-inference/decode/contamination.md)。`python3 decode/schedule.py` 复算时间与容量，`python decode/pipeline.py --out runs/pipe` 启动四个 CPU 进程执行两层模型。用 `python3 decode/plans.py` 比较[两机八卡的四种部署](../../docs/book/courses/distributed-inference/decode/choice.md)，时长为给定条件。

从第 16 章起，运行 `python3 context/read.py` 回读[跨进程的注意力合并](../../docs/book/courses/distributed-inference/context/lse.md)和 [Qwen3 换布局后的四轮预测](../../docs/book/courses/distributed-inference/context/resume.md)。`python3 context/boundaries.py` 复算恢复边界与迁移预算。可在 CPU 上另跑双进程实验，或用单张 GPU 核对打包与页地址。对照连续三步的发送量，判断[同一条历史是否值得搬迁](../../docs/book/courses/distributed-inference/context/decision.md)。`context/stress.py` 用单卡检验[大公共偏移对归并的影响](../../docs/book/courses/distributed-inference/context/packing.md)。

从第 22 章起，用 `python3 experts/read.py` 追踪[三进程分发与回送](../../docs/book/courses/distributed-inference/experts/dispatch.md)，再用 `python3 experts/balance.py` 为[热点选择副本](../../docs/book/courses/distributed-inference/experts/replication.md)。`experts/intervals.py` 回读 [H800 轨迹](../../docs/book/courses/distributed-inference/experts/timeline.md)，`experts/budget.py` 推算[分离部署的适用条件](../../docs/book/courses/distributed-inference/experts/compare-afd.md)。

第 28–32 章用 `python3 transfer/read.py` 回读[两个进程如何接力续写](../../docs/book/courses/distributed-inference/transfer/nixl.md)与[两幅图像的特征装配](../../docs/book/courses/distributed-inference/transfer/pieces.md)。用 `python3 transfer/ledger.py` 比较[同时占用的空间与链路](../../docs/book/courses/distributed-inference/transfer/joint.md)，再推到[第二个词元的交付时刻](../../docs/book/courses/distributed-inference/transfer/ledger.md)。

[下载分布式推理系统实验包](https://jnfkdsn.github.io/blog/examples/labs/distributed-inference.zip)

## 编译系统与硬件专题

<a id="processor"></a>

### 教学处理器 · 运算部件与整机

从[计算机组成与体系结构基础](../../docs/book/courses/computer-architecture/index.md)进入[数字电路与运算部件](../computer-architecture/processor/README.md)，用精确算术检查两种进位网络，读一次连续请求的波形。安装仿真器后还能修改 RTL 并生成自己的记录。

[从机器字到多周期电路](../computer-architecture/processor/MACHINE.md)把同一段求和程序交给指令参考、单周期机与多周期机，沿着一笔写请求核对接受、回应与提交。可以另行仿真整机或链接自己的程序。

[五级流水与按序提交](../computer-architecture/processor/PIPELINE.md)用同一段程序追踪指令重叠，比较独立和共享端口，看哪个空位会推迟提交。还可以让同一次加载在两份时间表中失败，再核对留下的寄存器值。

[缓存与主存请求](../computer-architecture/processor/STORAGE.md)在五级机上追一条脏行从写入到逐出的全过程。用矩阵行距和分块改变等待时间，再独立调节并发请求的前驱、缺失表和存储体。

[下载教学处理器实验包](https://jnfkdsn.github.io/blog/examples/labs/processor.zip)

<a id="tvm"></a>

### TVM 与 Relax

用同一份可执行程序计算两次，第二次只改偏置。[第一次执行](../../docs/notes/compile/tvm/01_execution.md)带你把[记录](../tvm/results/first_build.txt)里的函数和每一步调用对上。

[下载TVM 与 Relax实验包](https://jnfkdsn.github.io/blog/examples/labs/tvm.zip)

<a id="inductor"></a>

### Inductor 与分支批量化

把三次矩阵乘放到一批里，函数还会分别调用三次矩阵库吗？打开 [Pre-grad 图改写](../../docs/notes/compile/pytorch-compiler/inductor/01_pre_grad.md)与[调用点对照](./artifacts.md#inductor)，追到生成的 Python 代码。

[下载Inductor 与分支批量化实验包](https://jnfkdsn.github.io/blog/examples/labs/inductor.zip)

<a id="gemm"></a>

### Triton 与 GEMM 软件流水

同一块矩阵，调高流水级数后，数据搬运从哪一层开始变化？先读[两份现成的 IR](./artifacts.md#gemm)，再按[手册](../triton/gemm_pipeline/README.md)做离线编译。要比较耗时，继续到[完整 GEMM](../../docs/notes/compile/triton/cases/gemm.md)的设备测量。

[下载Triton · GEMM 软件流水实验包](https://jnfkdsn.github.io/blog/examples/labs/gemm.zip)

<a id="hardware"></a>

### GPU 与 NPU 的缓冲复用

[GPU 的最后一次读取](../../docs/notes/hardware/gpu/async_pipeline/slot_lifetime.md)和 [NPU 上的事件依赖](../../docs/notes/hardware/npu/ascend_mechanisms/events.md)都要防止下一块数据提前覆盖上一块。在同一目录运行 `python3 npu/event_order.py`，还可以枚举允许的事件次序。

[下载GPU 与 NPU 的缓冲复用实验包](https://jnfkdsn.github.io/blog/examples/labs/hardware.zip)

两个 Python 程序给出的是推演。实际执行矩阵指令和采集硬件计数需要对应架构的设备，见[硬件专题](../../docs/notes/hardware/index.md)。
