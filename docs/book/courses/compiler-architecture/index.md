---
area: 语言与编译
order: 32
description: 从部署条件推导系统分工，在 PyTorch、TVM、JAX 和 MLIR 中研究一次调用如何成为可复用的程序。另可用 MiniTensor 构造张量编译器。
---

# AI 编译器架构与系统设计

一支团队已经把模型里最耗时的乘法编成了很快的机器代码。部署同事拿到文件，发现自己仍然无法接收一条请求。他得知道权重从哪里来，几段代码按什么次序调用，出了错能不能重试。即使这些问题都有人回答，开发时用来组织调用的那个 Python 程序，也可能根本装不到部署机器上。

这门课研究**怎样把执行一个模型所需的决定，分给编译器、制品、宿主程序和运行时**。有些决定可以在模型交付前做好。有些要等用户给出输入，还有些得等设备完成上一次工作。把一项决定提前，通常也要把它依据的条件一起带到后来。

## 先追一次完整调用

读过矩阵乘法、能看懂 Python 函数就可以从[系统边界](./boundaries/responsibility.md)开始。第 2 章在两次计算之间保留一段 Python 行为，看看[一段程序怎样变成两张图](./boundaries/capture.md)。第 3 章回到调用者，研究[什么叫编译正确](./boundaries/contract.md)。第 4 章拿走编译进程，沿[一份实际交付的 CPU 程序](./boundaries/relax.md)找到组织执行的代码。

只读正文可以完成全部推理。想亲手重现，打开[架构实验手册](../../../../examples/compiler-architecture/boundaries/README.md)，先看已经保存的图和执行记录，再任选一个系统运行。不需要 GPU。

## 从源语言走到一份可复用的程序

如果关心一次 Python 调用究竟生成了什么，从第 5 章的[分阶段求值](./language/stages.md)进入。沿[模型的图签名](./language/signature.md)找回参数与返回方式，再追一条[广播轴怎样进入机器指令](./language/levels.md)。第 8 章研究[算子分解的时机](./language/timing.md)，第 9 章把不同入口放在一起，论证[每个源值怎样在图中得到保留](./language/correspondence.md)。

[表示对照实验](../../../../examples/compiler-architecture/representations/README.md)有三条可分别重现的路径。只用 Python 标准库也能检验为什么有些错误的广播会一直通过测试。

## 动手构造一套编译器

[MiniTensor 综合工程](../../../../examples/compiler-architecture/minitensor/README.md)有自己的语言、解释器和交付接口。第一阶段从一份 MLIR 张量图生成可独立装载的 CPU 共享库。可以先用 Python 跑标量解释，再[从 SSA 追到原生入口](../../../../examples/compiler-architecture/minitensor/LOWERING.md)，最后尝试[排查一份有缺陷的降低实现](../../../../examples/compiler-architecture/minitensor/practice/README.md)。

[第二阶段](../../../../examples/compiler-architecture/minitensor/FRONTENDS.md)让 Python 内嵌语言和 PyTorch 导出模型共用上一个阶段的编译器，另有一项[独立前端实践](../../../../examples/compiler-architecture/minitensor/practice/FRONTEND.md)。工程用到 [MLIR 的方言定义](../mlir/dialect/clamp.md)和[缓冲区与调用](../mlir/buffers/host.md)。正课和工程可以分开学习。

## 阅读目录

<!-- chapters -->

### 组织编译系统


<!-- chapter 1 从部署需求划定编译系统的边界 -->

- [第 1 章 · 1　编译器、宿主与运行时各自负责什么](./boundaries/responsibility.md)　从一个只有机器代码却接不住请求的服务，划出模型、编译系统与调用者的边界。
- [第 1 章 · 2　训练回调、离线部署与设备委托](./boundaries/deployment.md)　同一个评分函数换了运行环境，哪些控制逻辑必须保留，哪些决定可以预先完成？
- [第 1 章 · 3　参数绑定、版本与一次请求的边界](./boundaries/binding.md)　从一次权重更新推导代码、参数快照和请求状态各自能复用多久。

<!-- chapter 2 逐算子执行、图分段与整图编译 -->

- [第 2 章 · 1　逐算子执行、图捕获与编译区域](./boundaries/regions.md)　把源代码、交给后端的图和实际调用画在三层，判断各自能够说明什么。
- [第 2 章 · 2　从 torch.compile 的后端入口观察断图](./boundaries/capture.md)　在同一函数中开关宿主回调和整图要求，对照收到的 FX 图、两次执行和一次捕获失败。
- [第 2 章 · 3　编译区域的输入、输出与跨界存活值](./boundaries/cut.md)　由定义与使用关系推导一段图最少要交付哪些值，并区分宿主自己持有的参数。
- [第 2 章 · 4　图中断、运行失败与安全回退](./boundaries/effects.md)　在第二段计算前注入一次故障，从已写出的日志判断可以从哪里恢复。

<!-- chapter 3 程序语义与编译正确性的分层 -->

- [第 3 章 · 1　从源程序到机器实现的两层正确性](./boundaries/contract.md)　用调用者能观察的行为，分别检查前端翻译和后端实现，并给出组合推理的条件。
- [第 3 章 · 2　多返回值的别名、所有权与跨调用寿命](./boundaries/ownership.md)　用三次写后读取，分别检查输出是否彼此独立、是否破坏输入、能否留到下一次调用。
- [第 3 章 · 3　浮点归约次序与乘加收缩](./boundaries/rounding.md)　从 1 附近相邻的两个单精度数，算清哪一次舍入会让点积从非零变成零。
- [第 3 章 · 4　从批量变化定位数值差异](./boundaries/diagnosis.md)　固定每个点积的输入，区分实验观察、指令猜测和编译正确性的证据。

<!-- chapter 4 从模型到一次可追踪的 CPU 调用 -->

- [第 4 章 · 1　从 Relax 函数到可装载的 CPU 制品](./boundaries/relax.md)　分开构建和运行两个进程，查清一份 TVM 动态库里有哪些计算入口和控制信息。
- [第 4 章 · 2　沿 VM 寄存器追踪分配、写入与最后使用](./boundaries/slots.md)　从一次返回值的变化，找出乘积在哪里产生、谁还持有它，以及什么时候能清空引用。
- [第 4 章 · 3　宿主直接调用与整图入口的责任分配](./boundaries/host.md)　在同一个 TVM 模块里绕过 main，手工分配三份数组，比较两个入口各自接受哪些请求。
- [第 4 章 · 4　控制程序的编译与运行时观测边界](./boundaries/control.md)　沿 __vmtir__main 定位一次没有留下 VM 调用事件的矩阵乘，重建编译、加载、执行三者的关系。

### 语言、表示与算子体系


<!-- chapter 5 内嵌语言与分阶段求值 -->

- [第 5 章 · 1　内嵌语言中的静态值、符号张量与运行时数据](./language/stages.md)　一段 Python 函数可以生成另一段程序。沿着两次展开的循环，分辨谁在做加法、谁在记录加法。
- [第 5 章 · 2　显式构图、运算符重载与程序捕获](./language/capture.md)　比较一次符号加法与一次由编译器观察的宿主调用，确定构图接口对普通 Python 行为承担什么责任。
- [第 5 章 · 3　从 JAX 的跟踪、降低与编译读出调用签名](./language/jax.md)　把同一个乘数分别作为静态整数和动态标量，逐层核对 jaxpr、StableHLO 和可执行对象留下的实参。
- [第 5 章 · 4　数据依赖的分支与宿主副作用](./language/control.md)　沿一条布尔条件追到 stablehlo.case，分清跟踪两个分支、选择一个结果和保留一次外部观察。

<!-- chapter 6 模型导入与源接口还原 -->

- [第 6 章 · 1　torch.export 的图签名与参数绑定](./language/signature.md)　从只接收 x 的模块，恢复一份需要权重、偏置和输入的扁平图。
- [第 6 章 · 2　从 ATen 重载到目标操作的适用条件](./language/overload.md)　两个节点都叫 aten.add.Tensor，只有一个符合按列加一次偏置的目标操作。
- [第 6 章 · 3　扁平图的返回顺序与源语言的结果结构](./language/results.md)　比较四份导出程序，判断从哪份记录才能恢复一个张量、单元素元组、双元组和字典。
- [第 6 章 · 4　重复引用、张量视图与状态写回](./language/state.md)　用一次写入区分三种相同读数，再看原地更新怎样从操作列表移到图签名。

<!-- chapter 7 表示分层与信息保留 -->

- [第 7 章 · 1　中间表示丢失了哪些信息](./language/erasure.md)　用两份变成同一记录的程序，判断哪些问题以后仍有可能准确回答。
- [第 7 章 · 2　从索引映射到机器指令的广播轴](./language/levels.md)　沿同一处读取走过 Linalg、循环、地址和汇编，辨认每一层引入的决定。
- [第 7 章 · 3　单一表示、分层降低与保留高层程序](./language/organization.md)　一个晚到的设备选择怎样影响表示的组织，三种架构分别要维护哪些关系。
- [第 7 章 · 4　操作接口、来源追踪与验证的分工](./language/interfaces.md)　当一个源节点变成多个操作，怎样让通用算法查询语义，让诊断还能回到源程序。

<!-- chapter 8 基础算子、领域操作与分解时机 -->

- [第 8 章 · 1　基础算子的坐标语义与计算结构](./language/operators.md)　逐元素、广播、归约和收缩各自提供哪类推理能力，为什么一个 add 名称无法统领它们。
- [第 8 章 · 2　线性层的领域语义与算子分解](./language/linear.md)　沿真实导出图把 linear 分解成转置、addmm 与偏置，区分分解带来的新表示和计算实际执行的方式。
- [第 8 章 · 3　提前分解、延迟分解与整项委托](./language/timing.md)　同一个线性层交给不同后端时，哪些决定能提前做，哪些选择可能因此消失。
- [第 8 章 · 4　融合区域的外部使用与多结果交付](./language/fusion.md)　从穿出区域的值推导库接口必须交付的结果，再计算三种实现实际增加了哪些读写。

<!-- chapter 9 多前端之间的语义对应 -->

- [第 9 章 · 1　线性层与显式矩阵乘的权重方向](./language/weights.md)　相同的系数怎样在两种入口间重新编号，谁来支付转置与权重准备的代价。
- [第 9 章 · 2　行均值的广播轴与能区分错误的输入](./language/centering.md)　从两个都能通过检查的方阵程序，推导它们在哪些输入上会偶然相等，怎样构造更有效的检验。
- [第 9 章 · 3　沿计算图证明前端翻译的正确性](./language/correspondence.md)　把一次源调用拆成参数绑定、图求值和结果恢复，用拓扑归纳定位一项翻译缺少的前提。
- [第 9 章 · 4　多前端共用代码的条件与独立验证](./language/reuse.md)　让三类入口交给一份计算实现，区分图、调用包装、参数快照和数值保证各能复用到哪里。

<!-- /chapters -->
