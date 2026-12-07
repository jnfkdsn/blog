---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 0
title: Inductor 编译流程：阶段、产物与优化位置
updated: 2026-11-28
---

# Inductor 编译流程：阶段、产物与优化位置

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

Inductor 从 Dynamo 接收 FX 图和示例输入，最终返回一个可调用对象。中间经过几次表示转换：整理张量计算图，构造元素计算与存储表示，安排计算顺序，再生成 kernel 和调用代码。每一步都利用当前能够看到的信息作决定，优化也在这些处理过程中发生。

实现依据是 PyTorch `2.14.1+cu126`，commit `5c4886908584029761b579af026dcfb627c84070`。GPU 产物来自专题已有的 NVIDIA 参考实验。

<a id="map"></a>

## 1. 从 FX 图到可调用程序

下面按程序的处理顺序列出七项工作。各项优化由算子、配置和目标设备决定。阶段编号标明编译顺序，U1—U5 标出相应的实验或规划。

```text
Dynamo 捕获的 FX 图
    观察：graph_code 日志
    │
    ▼
① 早期图变换：pre-grad passes
    处理：利用高层算子结构改写 FX 图
    优化：满足条件的 Conv + BatchNorm 融合、早期模式替换
    观察：pre_grad_graphs 查看入口图；逐 Pass 变化可另行记录
    │
    ▼
② AOT 处理与 joint-graph passes
    处理：函数式化、算子分解；需要梯度时组织前向与反向
    优化：常量折叠、Attention → SDPA 识别              〔U4 扩展〕
          矩阵乘尺寸填充 pad_mm                        〔U3〕
          前后向划分时选择保存或重算                    〔② AOT〕
    观察：aot_joint_graph（训练联合图）、aot_graphs 日志
    │
    │ 交给后端编译的推理图，或分别编译的前向图、反向图
    │ → fx_graph_readable.py / fx_graph_runnable.py
    ▼
③ 后续图变换：post-grad passes
    处理：改写节点与连接，更新图中的类型、形状等信息
    优化：子图模式替换、冗余操作清理、局部性重排        〔③；U4 实践待补〕
    观察：post_grad_graphs 日志
    │ → fx_graph_transformed.py
    ▼
④ Lowering：FX → Inductor 计算与存储表示
    处理：建立元素计算、归约、buffer、外部调用或模板候选
    优化：表达式内联、物化与表达式切分                  〔U1 一、二段〕
          视图与索引映射                                〔Lowering 扩展方向〕
          构造分层归约                                  〔U2〕
          收集并比较库调用 / 模板候选                    〔U3，后续可继续选择〕
    │
    ▼
⑤ Scheduler：建立依赖，融合并安排执行顺序
    入口：建立节点、分析依赖、拓扑排序、清理死节点
          → ir_pre_fusion.txt
    优化：纵向 / 横向融合、循环重排                     〔Scheduler 章〕
          混合归约融合                                  〔Scheduler 扩展〕
          循环合并、索引反演                            〔后续扩展〕
          epilogue 融合、多模板候选定稿                  〔U3〕
          峰值显存重排                                  〔Scheduler 章〕
          组合 kernel                                   〔后续扩展〕
          计算与通信重叠                                〔分布式扩展〕
    观察：fusion / schedule 日志记录决策
    │ → ir_post_fusion.txt
    │
    ▼
⑥ 代码生成：kernel 源码 + 调用包装
    处理：写出计算、索引、mask、访存和启动代码
    优化：分块、persistent / looped 归约、索引化简      〔U2〕
          包装代码中的 buffer 复用与存储规划            〔U5〕
    观察：output_code / kernel_code 日志
    │ → output_code.py
    ▼
⑦ 编译、装载与运行时集成
    处理：编译 kernel、准备可调用对象
    优化：Triton / LLVM 的目标代码优化                   〔后端扩展〕
          kernel 配置调优与结果复用                     〔U2、U3，部分工作可更早发生〕
          CUDA Graphs 录制与重放                         〔U5〕
    观察：Triton 的 IR / GPU 代码、cudagraphs 日志、profiler
    │
    ▼
用户调用编译后的函数，输入张量 → 执行计算 → 返回结果
```

①—③处理的对象仍是 FX 图；④把张量操作变成 Inductor 的计算与存储表示；⑤把这些计算组织成调度节点；⑥生成程序源码；⑦准备执行这些源码对应的实现。矩阵乘候选、归约和存储安排会在几个阶段继续细化。

这条路径描述一次需要编译的调用。各层缓存命中时可以复用已有结果，部分 kernel 的编译或调优也可能延迟到首次使用。具体机制的覆盖深度见[专题覆盖表](./previous_plan.md#coverage)。

## 2. 图级处理与 AOT 交接

`compile_fx` 是组织这些工作的入口。它接收 Dynamo 的 FX `GraphModule`，准备分解规则、图划分函数以及前向、反向和推理编译回调，再交给 AOT。AOT 整理出一张需要编译的图时，就调用相应回调；回调继续执行 post-grad passes、Lowering 和后端编译。[入口实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L3114)

### 2.1 改写高层 FX 图

开始规范化和求导之前，AOT 通过传入的 pre-grad 回调运行早期图变换。此时图上还保留着较完整的算子结构。Pass 可以查找相邻节点或匹配一段子图，检查参数与使用关系，再建立替换节点，把消费者连接到新的结果。

**Conv + BatchNorm 融合**发生在这种高层结构仍然可见的时候：满足推理条件时，把固定的归一化参数合入卷积权重和偏置，减少后续单独执行 BatchNorm 的工作。其他早期模式改写也在这里利用算子间的关系。改写后的对象仍然是 FX 图，继续交给 AOT 处理。[① Pre-grad](./pre_grad.md)用同一卷积返回一个或两个结果，对照规则的选择。[pre-grad 实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pre_grad.py#L336)

### 2.2 整理语义并交付推理图或前反向图

AOT 先分析输入修改和共享存储关系，再在函数式化与算子分解的环境中，用 `make_fx` 重新追踪计算，形成新的 FX 图。例如，一个复合算子可以展开为几个 ATen 运算，原地更新则要记录更新后的值怎样交还给调用方。这些信息既影响交给编译器的图，也供外层运行包装恢复用户可见的行为。[图的重新追踪](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/_aot_autograd/graph_capture.py#L92)

需要梯度时，AOT 追踪前向与反向计算，形成联合图；随后图划分函数把它分成前向图和反向图。前向图的输出除了模型结果，还可能包含供反向使用的数据。**保存与重算的选择**发生在划分过程中：保存减少反向计算，重算减少跨越前后向的存储占用。

联合图在划分前经过 `joint_graph_passes`。**常量折叠**在这里提前处理可确定的常量计算；**Attention 模式识别**把匹配的子图替换为 SDPA；**矩阵乘尺寸填充**通过补齐和切片换取更合适的矩阵乘实现。这些改写改变了后续编译器接到的算子或形状。[joint-graph 实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/joint_graph.py#L699)

推理路径直接交付整理后的推理图。这个版本也会在推理编译回调中运行 joint-graph passes，因此其中的图改写可以服务训练和推理。两条路径的交接关系是：

```text
训练：联合前反向图 → joint-graph passes → 图划分
                                         ├→ 前向图 → 前向编译回调
                                         └→ 反向图 → 反向编译回调

推理：整理后的推理图 → 推理编译回调中的 joint-graph passes
                    → 后续图处理与编译
```

[② AOT 与联合图划分](./aot_joint.md)用真实前向和反向图展示一个 sigmoid 结果如何保存或重算。

### 2.3 整理交给 Lowering 的图

编译回调拿到具体的推理图、前向图或反向图后，进入内部编译流程。调试模块先保存输入图，对应 `fx_graph_readable.py` 和 `fx_graph_runnable.py`；内部编译再作 `view` 到 `reshape` 等形式整理，传播形状与类型信息，接着运行 `post_grad_passes`。

这个阶段继续在 FX 图上替换子图、整理操作形式，并维护改写后的形状和类型信息。**冗余操作清理**删除无用计算，**模式替换**把匹配的计算改成后端更适合处理的形式。例如，U1 的 `reuse3` 在输入图中使用 `aten.view`，整理后相应位置变为 `aten.reshape`。

得到的新图保存为 `fx_graph_transformed.py`。`compile_fx` 随后用它创建 `GraphLowering`，调用 `graph.run(*example_inputs)`，开始逐个处理 FX 节点。[post-grad 实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L177)

[③ Post-grad](./post_grad.md)沿一组 Softmax 图改写和一次 FX 节点重排，追踪交给下一阶段的计算。

## 3. Lowering：建立计算与存储表示

GraphLowering 接到经过图级处理的 FX 图，按依赖顺序访问节点，调用各算子的 lowering 函数，构造 Inductor 的计算与存储表示。这个过程逐步确定输入怎样读取、元素怎样计算、结果怎样被后续运算使用，最后把登记下来的操作交给 Scheduler。

### 3.1 输入表示与节点分派

GraphLowering 继承了 `torch.fx.Interpreter` 的遍历机制，并通过自己的节点处理方法构造 IR。遇到输入节点 `placeholder` 时，它根据输入的形状、类型、设备和步长建立 `InputBuffer`，描述运行时传入的数据。张量表示由 `TensorBox` 包装，后续算子可以从中查询形状，或取得元素的计算、读取方法。

遍历过程用一张 `env` 表保存“FX 节点 → 已构造的表示”。例如，处理 `a = x + b` 时，先从表中取出 `x` 和 `b` 的表示，再由 `call_function` 在 `lowerings` 注册表里找到 `aten.add.Tensor` 的翻译函数。函数接收这两个输入，构造加法的表示，返回后存入 `env`。后面的 ReLU 节点引用 `a` 时，就能取得这份结果。[节点分派实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L1405)

### 3.2 构造计算与访问方式

每个算子的 lowering 根据运算本身，选择需要建立的 IR 对象。

**逐元素运算**通过 `make_pointwise` 构造 `Pointwise`，记录计算范围、类型、设备和元素计算函数 `inner_fn(index)`。函数先取得输入在指定下标处的值，再描述加法、激活等计算。输入的 `make_loader()` 提供取得该值的方法：输入 buffer 对应读取，尚未物化的 `Pointwise` 则直接提供它自己的计算函数。

因此，消费者可以把前面的计算接进自己的计算体，这就是**表达式内联**。设 `x`、`b` 都是长度为 `N > 0` 的连续向量，`relu(x + b)` 的元素计算可以写成：

```python
# 计算体示意，i 是元素下标
value = ops.relu(ops.add(load_x(i), load_b(i)))
```

加法直接供 ReLU 使用，省去了中间数组的写入和读取。这里的 `ops` 是编译器的抽象操作；后续分析用它提取计算和读写信息，代码生成再把它落实为运行时执行的程序。[计算体构造](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/lowering.py#L779)

**变形、转置和广播**的 lowering 构造视图或下标映射。例如，转置后的 `[i, j]` 对应原输入的 `[j, i]`。能够直接映射到输入时，消费者按映射读取数据，从而省去为这些变换单独复制数组。[视图构造](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/lowering.py#L1535)

**归约运算**构造 `Reduction`，记录输出范围、归约范围和合并方式。构造时还会根据归约长度、输出规模、设备和配置选择是否**拆分归约**：先计算多个部分结果，再合并，以中间读写和合并成本换取更多并行工作。[归约构造与拆分](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1977)

**矩阵乘等运算**可以构造外部调用或模板候选。对应的 lowering 根据输入和配置准备库调用、Triton 等实现，进入**算法选择**，比较哪种实现更合适；启用多模板路径时，还会把候选留给 Scheduler，结合后续计算的融合机会继续选择。[矩阵乘 lowering](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/kernel/mm.py#L326)

### 3.3 结果登记与调度交接

每个节点的 lowering 返回后，`run_node` 还会检查结果用途和表达式大小。需要保存一项计算时，`realize()` 将计算体放入具名的 `ComputedBuffer`，记录布局并登记操作；此后构造的消费者通过 buffer 读取取得结果。

这里的优化是**物化与重算的选择**：多个消费者使用同一表达式，或连续内联使表达式变大时，编译器会用操作计数和读取数估计成本，权衡保存结果的读写开销与分别展开计算的成本。具体判断和实验见 [U1 第一段](./01_realization_and_fusion.md#materialization)。[物化实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10738)

返回给调用方的计算结果也需要安排存储。在 `relu(x + b)` 中，最终结果的计算体已经包含加法，因而可以只登记一个完成加法和 ReLU 的计算。物化建立的是编译期描述，后续融合仍可改变中间结果的传递方式，运行程序再准备最终需要的存储。

处理完输出节点后，GraphLowering 已经记录输入、输出和待调度操作。Scheduler 从这些操作中提取读写关系，建立调度节点，经过初步整理后打印 `ir_pre_fusion.txt`。这份文件反映的既有 Lowering 作出的表示与实现选择，也有 Scheduler 已完成的依赖分析。

## 4. Scheduler：从计算依赖到执行安排

Lowering 留下待调度的操作。Scheduler 建立读写依赖并排出初始顺序，在 `ir_pre_fusion.txt` 中可以看到这些节点。随后它组合能够共同执行的计算，在合法顺序中安排各组，记录 buffer 的最后一次使用，再打印 `ir_post_fusion.txt`。后端按这份安排生成 kernel 和调用代码。[Scheduler 的调度流程](./scheduler.md#第一节-调度流程)

## 5. 代码生成、编译与执行

`GraphLowering.codegen` 创建 Scheduler 后调用 `scheduler.codegen()`。Scheduler 按安排好的顺序访问节点，根据设备和节点类型选择生成方式，同时向 wrapper 写入相应的分配、调用和释放操作。最终形成计算代码与宿主端调用代码。[生成入口](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L2994)

### 5.1 把计算体写成 kernel

对于生成 Triton 的节点，后端取得计算范围和归约范围，安排一个程序块处理哪些元素，再为计算体提供对应的下标。调用计算体时，抽象的 `ops.load`、算术操作和写入由代码生成处理器接收，逐步写成 `tl.load`、临时值计算、`tl.store` 等代码；下标范围决定访问位置和尾部 mask。[计算体生成](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L2588)

**分块选择**在安排迭代范围时决定每个程序块承担的工作量。对于归约，**persistent 与 looped 组织**决定在程序块内覆盖整个归约范围，还是分批循环处理，以适应不同的行长和资源需求。写出访问表达式时，**索引化简**减少重复地址计算，**公共子表达式消除**让相同计算复用已生成的临时值。 [U2 的行归约代码对照](./02_reduction_codegen.md#looped)给出了两种组织在真实 kernel 中的读写顺序。

模板节点通过选定模板生成计算，并接上允许融合的部分；外部调用节点则生成对已有实现的调用。于是，同一张图可以包含自动生成的 Triton kernel 和库调用，两者由相同的宿主端程序组织执行。

### 5.2 生成分配与调用代码

每个 kernel 还需要输入地址、输出地址、启动网格和 stream。wrapper 按调度顺序写出这些准备工作：接收输入，准备输出和中间存储，发起计算，在最后一次使用之后释放引用，最后返回结果。在 Python wrapper 路径中，这些内容可以在 `output_code.py` 的 `call` 入口看到。

**buffer 复用**利用最后使用信息，让后续结果使用已不再需要、且大小、布局和别名等条件允许复用的存储；启用存储规划时，还可以将多个分配安排到内存池。这里的选择影响运行时分配和峰值空间。

例如，已有 `reuse5` 产物的 `call` 准备两个输出 buffer，把五个输入和两个输出地址交给融合 kernel，再返回输出。kernel 负责数值计算，wrapper 负责把这次执行所需的对象接起来。下面 §6 给出对应代码。

### 5.3 编译并装载生成的程序

Python wrapper 源码写入代码缓存后，由 `PyCodeCache` 加载为模块。装载时，模块中的 `async_compile.triton(...)` 把 kernel 源码交给编译设施，由 Triton 经过自身 IR 和目标后端转换为 GPU 代码，准备可启动的实现；`async_compile.wait(...)` 等待已提交的编译工作。[模块装载](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L3094)、[kernel 编译入口](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/async_compile.py#L442)

后端生成的候选配置还可以经过**自动调优**：编译并测量不同块大小、warp 数等配置，保留较快的实现。具体编译和调优工作可以在编译期间或首次使用时完成。**编译缓存与调优缓存**在适用条件满足时复用已有代码和选择结果，减少重复编译、测量的开销。

生成模块提供 `call` 等入口。Inductor 将它们连同输出、设备等元信息组织成编译结果，作为编译回调的返回值交还给 AOT。CPU 路径会生成并装载对应的 C++ 等实现，宿主端仍承担输入准备、调用与结果返回的工作。

### 5.4 接回用户调用

Inductor 为编译结果安装所需的运行包装，AOT 再依据先前记录的信息处理输入更新、输出别名，以及训练时前后向函数的连接。经过这些包装，用户仍然按原函数的方式传入张量并取得结果。

启用 **CUDA Graphs** 且程序满足条件时，运行包装会预热、录制一段 GPU 工作，之后通过重放减少主机逐个发射 kernel 的开销。它复用的是工作提交方式，每次调用仍处理本次输入。[运行包装入口](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/output_code.py#L842)

第一次调用可能包含编译、调优和录制；后续调用在缓存及复用条件满足时，直接执行已准备好的程序。U0 的计时实验将这些准备开销与稳定执行耗时分开测量。

<a id="artifacts"></a>

## 6. 把观察文件连成一次变化

### 6.1 文件与阶段的对应关系

编译过程在几个位置保存当前表示。前五项依次展示输入图、改写后的图、调度节点和生成程序；后两项提供复现与环境记录。

| 文件 | 保存的对象 | 适合回答的问题 |
|---|---|---|
| `fx_graph_readable.py` | 进入后端内部编译流程的 FX 图，位于本章③之前 | 后端接到了哪些张量操作？ |
| `fx_graph_transformed.py` | post-grad 处理后的 FX 图 | 进入 Lowering 前，哪些算子或连接发生变化？ |
| `ir_pre_fusion.txt` | 建立依赖、排序和清理后的初始调度节点 | 哪些计算已内联，哪些结果有独立 buffer？ |
| `ir_post_fusion.txt` | Scheduler 完成融合及后续安排后的节点 | 哪些节点成为一组，执行安排怎样变化？ |
| `output_code.py` | kernel 与调用包装源码 | 最终写出了哪些计算、访存、分配和调用？ |
| `fx_graph_runnable.py` | 对输入 FX 图补上复现配置和输入构造的脚本 | 怎样单独复现这张图的编译？ |
| `run_info.json` | 实验脚本保存的版本、输入与产物记录 | 这组结果对应什么环境和案例？ |

`fx_graph_readable.py` 与 `fx_graph_runnable.py` 来自同一个调试入口，分别服务阅读与复现。它们接在 AOT 交付具体图之后；更早的函数式化、图划分和 joint-graph 改写，可以通过 §6.4 的阶段日志观察。

### 6.2 reuse5：三个节点怎样变成一个 kernel

已有 `reuse5` 参考结果展示了各阶段怎样共同形成执行程序。输入是五个长度为 `N = 2**24` 的 `float32` CUDA 向量，输出是逐元素正弦，以及按每行 1024 个元素组织的行和：

```python
def reuse5(x1, x2, x3, x4, x5):
    a = x1 + x2 + x3 + x4 + x5
    return a.sin(), a.view(16384, 1024).sum(1)
```

[FX 图](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/fx_graph_transformed.py)中还能直接看到加法、sin、reshape 和 sum。Lowering 处理这组计算时，复用判断为 `a` 建立了独立 buffer，于是[融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/ir_pre_fusion.txt)有三个节点。下面按数据含义简写：

```text
op0：五个输入逐元素求和 → buf0
op1：读取 buf0，计算 sin → buf1
op2：读取 buf0，计算行和 → buf2
```

[融合后 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/ir_post_fusion.txt)把这三个节点放进一个融合组。融合组保留各子节点的计算与依赖。后端把组内计算写成同一个 kernel，结果见[生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/output_code.py)。

在这份结果中，kernel 加载五个输入并求和，直接用求和值计算 sin 和行归约。调用包装只分配两个输出：

```python
# 从参考产物中摘出输出分配；kernel 调用用语义名称简写。
buf1 = empty_strided_cuda((16777216,), (1,), torch.float32)
buf2 = empty_strided_cuda((16384,), (1,), torch.float32)
fused_kernel(x1, x2, x3, x4, x5, buf1, buf2)
return buf1, buf2
```

这份产物把三个阶段连在一起：Lowering 用 `buf0` 表示可被复用的加法结果；Scheduler 把生产者和消费者组织成融合组；代码生成让它们共享 kernel 内的求和值，wrapper 因而只准备最终两个输出的存储。

### 6.3 根据变化缩小源码范围

比较产物时，保持输入、配置和缓存条件可比，先确定差异出现在哪两个观察点之间，再查这段工作的实现。

| 观察到的变化 | 优先追查的范围 | 怎样进一步确认 |
|---|---|---|
| 后端输入 FX 图已经不同 | pre-grad、AOT 分解、joint-graph 改写、图划分 | 补看更早的图，定位第一次改写 |
| 输入 FX 相同，transformed FX 不同 | 图规范化、post-grad passes | 看 pass 记录、模式注册及匹配条件 |
| transformed FX 相同，pre-fusion IR 不同 | Lowering，以及 Scheduler 的节点建立、依赖分析和清理 | 查新增节点的计算体与来源，再找负责创建或删除它的位置 |
| pre-fusion 相同，post-fusion 不同 | Scheduler 融合、循环整理、模板定稿和执行重排 | 看融合或调度日志，核对相应条件 |
| 调度 IR 相近，生成源码不同 | 目标后端代码生成、配置生成、包装和存储规划 | 对照索引、kernel 数量、分配和调用参数 |
| 生成源码相同，执行时间或时间线不同 | 调优选择、设备编译产物、运行包装、缓存与测量条件 | 对照实际配置、GPU 代码、profiler 及重复测量 |

沿表中的范围找到具体调用，再用前后 IR、配置或决策日志核对变化原因。分析执行时间时，还要结合实际 kernel 配置和 profiler 时间线，区分计算、主机发射与测量波动。



<a id="exports"></a>

### 6.4 保存阶段快照与决策日志

`fx_graph_*.py`、`ir_pre_fusion.txt`、`ir_post_fusion.txt` 和 `output_code.py` 由 PyTorch 的 Inductor 调试模块生成，实验脚本负责启用和收集；`run_info.json` 由脚本另外保存。[官方调试教程](https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html)

这些文件主要用于检查和复现编译过程。其中两份 `.txt` 是调度节点的可读打印；部署模型时使用的 `torch.export`、AOTInductor 包装等产物有各自的保存与加载方式，见[部署章节](../../07_export_aot.md)。

**阶段快照。** 设置 `TORCH_COMPILE_DEBUG=1`，或在 `torch.compile` 中指定 trace 开关和保存目录：

```python
compiled = torch.compile(
    model,
    options={
        "trace.enabled": True,
        "trace.debug_dir": "./compile-debug",
    },
)
result = compiled(*inputs)  # 用实际输入触发这次编译
```

将准备好的 `model` 和 `inputs` 代入，首次触发编译后，每张图的文件保存在调试目录的相应子目录。训练的前向和反向可以各有一组产物。[本版本 trace 配置](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/config.py#L2870)

**阶段与决策日志。** `TORCH_LOGS` 按名称启用输出，当前版本的常用入口如下：

| 想看什么 | `TORCH_LOGS` 中的名称 | 输出含义 |
|---|---|---|
| Dynamo 捕获的图 | `graph_code` | AOT 处理之前的 FX 代码 |
| 早期图变换入口 | `pre_grad_graphs` | pre-grad passes 开始前的图 |
| 训练的联合图 | `aot_joint_graph` | 划分之前的前向与反向联合图 |
| AOT 交给后端的图 | `aot_graphs` | 推理图，或划分后的前向、反向图 |
| 后续图变换结果 | `post_grad_graphs` | post-grad passes 之后的 FX 图 |
| 调度节点快照 | `ir_pre_fusion,ir_post_fusion` | 对应融合前后两份 IR 的文本内容 |
| 调度与融合判断 | `schedule,fusion` | 候选、依赖、接受或拒绝融合等决策信息 |
| 生成的程序 | `output_code,kernel_code` | 完整生成代码或单个 kernel 的代码 |
| CUDA Graphs 包装 | `cudagraphs` | 相关运行包装的调试信息；具体输出随实际路径产生 |

例如，在 blog 根目录使用 GPU Python 环境运行 U0 模型，同时保存 Dynamo、AOT 和 post-grad 三个位置的图：

```bash
mkdir -p examples/pytorch-compiler/inductor/u0/runs
TORCH_LOGS="graph_code,aot_graphs,post_grad_graphs" \
  python examples/pytorch-compiler/inductor/u0/inspect_model.py \
  2> examples/pytorch-compiler/inductor/u0/runs/pipeline.log
```

`pipeline.log` 中的标记区分这三处图，Inductor 文件目录由脚本打印。U0 使用 `no_grad`，展示推理路径；观察训练时，使用需要梯度的程序并执行反向，加入 `aot_joint_graph` 日志。调度日志则可改用 `ir_pre_fusion,ir_post_fusion,fusion`。

缓存命中会直接复用已有结果。U0 通过新的缓存目录和图缓存配置触发编译；观察自己的模型时，也应确认本次执行了要研究的编译阶段。日志还可以通过 [`torch._logging.set_logs`](https://docs.pytorch.org/docs/stable/generated/torch._logging.set_logs.html) 在 Python 中配置。

**更细的中间过程。**

- **整个编译过程的报告。** `TORCH_TRACE=<目录>` 收集结构化编译日志，`tlparse` 将其整理成可浏览的报告，用于查看断图、重编译、不同图及对应产物。`tlparse` 需要单独安装，输出覆盖本次实际经过且记录了信息的路径。[官方使用方法](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html#tlparse-torch-trace)
- **某个 FX Pass 前后的图。** 本版本的 `INDUCTOR_LOG_URL_FOR_GRAPH_XFORM=<已有目录>` 开关会为接入 `GraphTransformObserver`、且创建或删除了节点的变换保存前后 `.dot` 图；需要 `pydot`。这些文件可以用 Graphviz 渲染。需要某个精确位置的文本时，可以在调试器或自己的 Pass 回调中用 `gm.print_readable(print_output=False)` 保存当前 FX 图。[观察器实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/fx/passes/graph_transform_observer.py#L140)
- **Triton 继续编译的产物。** 当前环境的 Triton 3.8.0 提供 `TRITON_KERNEL_DUMP=1` 与 `TRITON_DUMP_DIR=<目录>`。走到实际 kernel 编译时，可以保存后端经过的阶段产物；NVIDIA 路径包含 TTIR、TTGIR、LLVM IR、PTX 和 cubin 等。它们适合研究 Inductor 生成的 Triton 程序怎样继续变成 GPU 代码；查看某个内部 Pass 的逐次变化时，再使用 Triton/MLIR 对应的 IR 打印选项。

阶段快照定位变化，决策日志解释选择，逐 Pass 或设备编译产物继续缩小实现范围。U1 主要对照融合前后 IR、生成代码和 `fusion` 日志。

<a id="source"></a>

## 7. 源码入口与观察任务

调用关系由 `compile_fx`、AOT 回调、GraphLowering 和 Scheduler 连接起来。下表列出对应入口，函数内部的具体优化继续沿各专题展开。

| 源码入口（固定 commit） | 处理与交接 |
|---|---|
| [`_compile_fx_main`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L3114) | 准备编译回调、分解规则和图划分函数，交给 AOT |
| [`partition_fn`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2466)、[`compile_fx_forward`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2621) | 分别组织训练划分与前向/推理图编译，接入 joint-graph 处理 |
| [`GraphLowering` 的创建与 `graph.run`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L1625) | 将整理后的 FX 图交给 Lowering，构造计算与存储表示 |
| [`Scheduler._init`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4256) | 建立依赖、融合、定稿和排序，记录 buffer 使用关系 |
| [`GraphLowering.codegen`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L2994) | 启动调度和后端生成，再完成 wrapper 源码 |
| [`_compile_to_module_lines`](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L3094) | 写出并装载 Python wrapper 模块，取得可调用入口 |

`graph.run(*example_inputs)` 属于构造编译器 IR 的过程；生成模块的 `call(args)` 接收实际张量并启动计算。

对照 §6 的 `reuse5` 产物，记录每份文件中的表示及已经发生的变化，再沿上述入口核对交接。重新生成产物的方法见[实验入口](../reference_results.md#本地运行与结果保存)。

结合产物回答：

1. 对同形状的 `float32` CUDA 输入，`return torch.sin(x + y)` 的 FX 图包含加法和 sin，融合前 IR 却可以只有一个计算节点。这个变化发生在什么过程中？
2. `reuse5` 的融合前 IR 有 `buf0`，最终包装只分配 `buf1`、`buf2`。从哪两份产物能够解释中间数组的去向？
3. 两次运行生成的 `output_code.py` 相同，其中一次更快。下一步需要补看什么，才能区分配置选择、运行包装和测量条件的影响？

[Scheduler 的调度与优化](./scheduler.md)从建立依赖讲到融合和节点重排。其他阶段的深入方向见[专题覆盖表](./previous_plan.md#coverage)。
