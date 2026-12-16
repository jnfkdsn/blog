---
order: 6
title: GraphLowering：计算与存储选择
updated: 2026-11-30
---

# GraphLowering：计算与存储选择

FX 图记录的是“对哪些张量调用哪些算子”。为了生成 kernel，编译器还要知道：**给定输出下标，应该读取哪里、计算什么；结果要不要单独保存；复杂算子可以采用哪些实现。** GraphLowering 把这些选择写进 Inductor IR。

内联与物化只是其中一组决定。视图、布局、分层归约和矩阵乘选型也在这条转换过程中形成，随后由 Scheduler 和代码生成继续完善。

## 4.1 从 FX 节点到计算体

`GraphLowering` 继承 `torch.fx.Interpreter`。解释器按依赖访问 FX 节点，把前面节点的结果作为后面节点的参数；GraphLowering 为这些访问提供自己的处理方法，结果通常是 IR 对象。

```text
placeholder → 为张量输入建立 InputBuffer；标量/符号输入另行登记
    ↓
call_function → 按 ATen target 查找 lowering
    ├─ 逐元素运算：建立 Pointwise 计算体
    ├─ 归约：建立 Reduction，必要时拆成多层
    ├─ 视图：组合下标映射和存储关系
    └─ 库/模板操作：约束输入布局，准备合法实现候选
    ↓ 每个节点的收尾：检查复用、表达式规模、输出约束
output → 确定返回值的表示，登记输出
    ↓
具名计算、视图、外部调用和模板候选 → Scheduler
```

算子注册由 [`register_lowering`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/lowering.py#L536)完成。`GraphLowering.call_function` 查表调用转换函数；允许 fallback 的算子可以保留为外部调用，缺少实现或不满足支持条件时会报告相应错误。

### 给定下标怎样求值

对于 `a = x + y; r = relu(a)`，逐元素 lowering 构造的关系可以写成下面的示意代码：

```python
def a_at(i):
    return ops.add(x_at(i), y_at(i))

def r_at(i):
    return ops.maximum(a_at(i), 0)
```

`i` 是输出元素下标，`ops` 描述读取和标量运算。这里构造的是“每个元素怎样计算”的函数，编译器还可以反复解释它：统计读取和操作、提取依赖，或生成 Triton 代码。

[`make_pointwise`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/lowering.py#L732)负责取得各输入的 loader，并构造这个计算体。输入尚为 `Pointwise` 时，loader 可以调用其内部计算；输入已有独立 buffer 时，loader 表达从 buffer 读取。

`TensorBox` 是传递张量表示的句柄，`StorageBox` 包装当前存储或计算来源。物化时替换盒内表示，使后续使用者通过同一个句柄取得更新后的来源。这也解释了为何一次 `realize()` 能影响之后的 loader。

<a id="materialization"></a>

## 4.2 内联、物化与表达式切分

### 保存和重算的成本

未单独保存的逐元素结果可以嵌入使用者的计算体。若两个使用者都需要 a，就各自展开 a 的表达式。为 a 建立独立 `ComputedBuffer` 后，a 成为一个可调度的计算节点，使用者改为读取它。

两种选择的直接成本是：

```text
保存 a：算一次 a + 写 a + 使用者读取 a
展开 a：每个使用者读取 a 的原输入并计算 a
```

编译器还要处理强制需要实体输入/输出的边界、布局和修改约束；当表达式持续增长时，也会考虑切断。`realize()` 在编译期建立 IR；真正的分配与访问由最终程序执行。Scheduler 后续融合可能再次消去内部 buffer 的实际读写。

<a id="source-decision"></a>

### 从 FX 的使用者走到物化判断

[`StorageBox.should_realize_on_reuse`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10823)接收 GraphLowering 对复用结果的查询，检查表达式种类、操作规模和读取数。普通 GPU 逐元素路径在当前配置下，常见触发条件是操作计数超过 30，或不同读取数超过 4。内联汇编和 CPU 重运算另有判断。

读取数按读取表达式统计。同一张量的 `x[i]`、`x[i+1]` 可以贡献两次不同读取；完全相同的读取可由计数时的 CSE 合并。操作计数也包含 load、常量等抽象操作。它是粗略的成本代理，无法完整表达一个 tanh 与一个 add 的实际耗时差别。

[`GraphLowering.run_node`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L2239)在节点转换之后调用 `result.mark_reuse(len(n.users))`。`n.users` 来自 FX 图，描述有多少不同节点直接使用这个结果。TensorBox 把调用交给包装其计算的 StorageBox，后者的实现是：

```python
def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
    if self.should_realize_on_reuse(users, graph_reuse=graph_reuse):
        self.realize()
```

这把“需要复用”与“决定保存”分成了两步。`should_realize_on_reuse` 先要求 `users > 1`，且当前表示为 Pointwise 或 Reduction；通过这层检查后才估计成本。GPU 加法例子没有内联汇编，也不进入 CPU 重运算分支，最终来到下面这段源码：

```python
if self.has_large_inner_fn():
    return True
return graph_reuse and self.num_reads() > config.realize_reads_threshold
```

`has_large_inner_fn` 比较操作计数与阈值，`num_reads` 取得不同读取表达式的个数。两者都来自对计算体的分析。[`inner_fn_opcount`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1123)切换 `ops` 的处理器，再执行同一份计算函数：

```python
opcounter = OpCounterCSE(V.MockHandler())
with (
    V.set_ops_handler(opcounter),
    patch.object(FlexibleLayout, "allow_indexing", True),
):
    self.inner_fn(*self.inner_fn_args())
    return opcounter.getvalue()
```

此时 `ops.load`、`ops.add` 把读取和运算登记到计数器。相同表达式先经 CSE 去重，因此它统计的是这次表达式展开后的工作。GPU 数据尚未参与数值计算。

把已有的 `reuse3` 代入：

```python
# 三个输入均为长度 16777216 的向量
a = x1 + x2 + x3              # reuse3
return a.sin(), a.view(16384, -1).sum(dim=1)
```

加法结果的两个直接使用者是 sin 和 view。view 再把计算交给 sum；当前复用检查读到的 `users` 为 2。以下计数由实际 Pointwise 计算体与计数器核对，使用默认 GPU 阈值 30 和 4：

| a 的表达式 | 操作数：读取＋加法 | 不同读取数 | 操作数 > 30 | 读取数 > 4 | 本次复用判断 |
|---|---:|---:|---|---|---|
| 三个输入求和 | 3＋2＝5 | 3 | 否 | 否 | 展开 |
| 四个输入求和 | 4＋3＝7 | 4 | 否 | 否 | 展开 |
| 五个输入求和 | 5＋4＝9 | 5 | 否 | 是 | 物化 |

三输入时，融合前的两个节点各自计算输入之和。五输入时，`mark_reuse` 调用 [`realize`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10739)，把 Pointwise 包进 ComputedBuffer，随后登记名称和操作：

```python
self.data.name = V.graph.register_buffer(self.data)
V.graph.register_operation(self.data)
```

因此 `reuse5` 的加法成为独立的 buf0，之后创建的 sin 和归约 loader 都能通过这个名称读取它。这个改变会进入 `ir_pre_fusion.txt`；Scheduler 继续决定这些计算能否重新合并。

```bash
python examples/pytorch-compiler/inductor/fusion/observe.py reuse3 reuse5
```

入口：[U1 观察脚本](../../../../../examples/pytorch-compiler/inductor/fusion/observe.py)。对照源码回答两个问题：四输入为何恰好没有越过阈值？若 a 已经因图输出要求成为 ComputedBuffer，再调用 `should_realize_on_reuse` 时最前面的类型检查会怎样处理？已有四输入与相邻切片实验可继续用于核对。

### 单个使用者也会切断表达式

表达式过长时，重复索引、操作数和编译成本都会增长。`has_exceeded_max_reads` 检查累计读取数、内部规模等条件，`realize_hint` 再根据当前表示决定是否物化。

例如，九个邻域位置都要计算同一个点变换 f：

```text
out[i,j] = Σ f(x[i+di,j+dj])
```

如果 f 一直展开，邻近输出也会重复计算 f 的重叠输入。提前保存 `a=f(x)` 会增加一次写回，却可能省去大量重算。逐项构造求和时，阈值还可能先切出“已累加的部分和”，随后项从这个部分和继续计算。因此要看被命名的计算体，才能知道实际保存的是 f 的结果还是局部加法结果。

已有 `tone_box3x3_default` 对照同时展示了这种切分与强制保存 f 的方案。改变阈值后，应比较前融合 IR 中的切分点、最终重复的昂贵运算和耗时，而不是只数 buf 个数。

<a id="views"></a>

## 4.3 视图 Lowering 与复制选择

视图 Lowering 要回答的是：**给定结果中的一个下标，应从输入的哪个位置取到这个元素？** 转置、切片和 reshape 都会改变这种对应关系。Inductor 将它们表示为 shape/stride 或下标映射，供后续计算使用。

有了映射，编译器就可以选择在哪里生成实际数据：下游逐元素计算可以直接按映射读取输入；能共享原存储的返回值可以保留为视图；需要新的存储排列时，再把元素写入目标 buffer。这里的优化机会是省去中间复制，或把重排读取与下游计算一起完成。

### 视图把输出下标映射回输入

令 `A = torch.arange(12).reshape(3, 4)`，其 stride 为 `[4,1]`。转置视图 `T = A.t()` 的形状是 `[4,3]`、stride 为 `[1,4]`：

```text
T[i,j] = A[j,i]
地址偏移 = j×4 + i
```

计算 `T * 2` 时，Lowering 可以把这段映射嵌入 loader，直接从 A 读取，再写出乘以 2 的结果。返回 T 时，wrapper 可以返回共享 A 存储的新视图。前者把视图访问接入计算，后者保留 PyTorch 的视图语义；二者都省去了中间转置矩阵的复制。视图共享存储的约定见 [PyTorch Tensor Views](https://docs.pytorch.org/docs/2.14/tensor_view.html)。

视图改变的是每个逻辑下标怎样到达底层元素。源码中的 [`ReinterpretView`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L4179)及其他 View 类保存或组合这些映射，普通逐元素计算继续通过 loader 使用它们。

### 非连续 reshape 为什么需要搬运

若将 T 按逻辑顺序拉平，其元素值依次为：

```text
0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11
```

这些元素在 A 中的偏移也依次为 `0,4,8,1,5,9,…`，相邻偏移之差发生变化，无法用一个固定的一维 stride 表达。因此，返回 `A.t().reshape(-1)` 时需要形成符合这个顺序的新结果。计算体可以直接按映射读取 A，最后只写一次目标向量。

如果拉平结果还要乘以 2 再返回，读取映射可以继续接入乘法，只写最终结果。是否需要中间 buffer，要结合消费者和返回约定判断；下标映射把这种选择留给后续编译。

本次 GPU 对照中，`view` 没有计算节点和 Triton kernel；`flatten` 生成一个复制/重排 kernel。wrapper 前者返回视图，后者准备长度 12 的输出。

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py view
python examples/pytorch-compiler/inductor/stages/gpu.py flatten
```

查看两个 `output_code.py` 的返回语句，再在后者找到读取地址。将输入改为 `[1,12]` 后，预测转置再拉平是否还需要这种重排。

## 4.4 布局选择与约束传播

### shape 描述元素，layout 决定地址

同样的 `[M,N]` 可以采用行连续、列连续或带间隔的存储。逐元素生产者若尚未决定输出 stride，可以选择让后续使用者更方便的布局；库调用、外部输入和输出约定则可能要求特定布局。

Inductor 用 [`FlexibleLayout`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L4856)表达尚可选择的布局，`FixedLayout` 表达已经确定的尺寸、步长与偏移。消费方提出约束后，有三种常见处理：

```text
生产者布局可选 → 让生产者直接写成所需布局
已有布局兼容   → 保留当前存储/视图
已有布局不兼容 → 插入复制或重排，形成兼容输入
```

### 从消费者要求追到布局决定

沿用上一节的转置结果 T：形状 `[4,3]`，stride `[1,4]`。假设选定的外部实现要求连续的 `[4,3]` 输入，其精确 stride 应为 `[3,1]`。实现对应的 Lowering 会提出这个要求，最终进入 [`ExternKernel.require_strides`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L7660)。

该函数先看生产者能否满足要求，再考虑复制。对于形状 `[4,3]`，代入三种输入表示，会得到以下判断：

| 传入的表示 | 源码判断 | 留给后续代码生成的结果 |
|---|---|---|
| 尚未固定布局的逐元素结果 | 检测到 `FlexibleLayout`，按 `exact_strides=[3,1]` 固定布局 | 生产者直接按 `3*i+j` 写出结果 |
| 已有 stride `[3,1]` 的 buffer | 已有布局与要求匹配 | 沿用原 buffer |
| 共享 A 存储的 T，固定 stride `[1,4]` | 已有布局与要求不匹配，进入 `copy_input` 分支 | 建立新结果，按 T 的映射读取，按 `[3,1]` 写入 |

第一行中的布局尚未成为运行时存储事实，编译器可以直接决定生产者的写入方式。第三行的 A 已经由调用者提供；仅把 T 的 stride 从 `[1,4]` 改成 `[3,1]` 会读到另一组元素，因而需要产生符合新排列的数据。其元素对应关系是：

```text
新结果[i,j] = T[i,j] = A[j,i]
读取偏移：4*j + i
写入偏移：3*i + j
```

`copy_input` 建立的是一段复制计算，后续 Scheduler 仍可能把它与相邻计算融合。布局要求在这里得到满足，最终 kernel 的边界在后面决定。

还有一种较宽松的要求是 `require_stride_order`：它只约束哪些维度的步长更小，允许符合该顺序的带间隔布局。`require_exact_strides` 则要求具体步长。两者共用 `require_strides` 的判断流程，接受的已有布局范围不同。

### 布局选择的收益与成本

让生产者直接采用消费者要求的布局，可以省掉一次转换的读取、写入和临时存储。对已经固定的输入，转换会增加这些成本，收益来自更合适的访问方式或获得可用的库、模板实现。多个消费者若要求不同布局，还要考虑哪一个保留原表示、哪一个接受转换。

这些选择分布在图级布局偏好、算子 Lowering 和消费者约束中。上面的 `require_strides` 路径负责满足一项已经提出的要求，使用“适应布局 → 检查兼容 → 复制”的分支作决定；算子实现是否值得采用，则由具体实现的启发式或候选比较继续判断。

布局与循环次序需要分开：layout 规定同一元素的地址，loop order 规定先算哪个元素。两者共同影响连续访问，Scheduler 还能在固定地址关系下调整遍历顺序。

**推演题：** 对 `[3,4]` 的 A，如果只返回 `A.t()`，所需信息是新数据还是新 shape/stride？如果下一个库调用强制要求输入为连续 `[4,3]`，新增搬运应读取和写出哪些元素？

<a id="split"></a>

## 4.5 分层归约

### 独立输出过少时，怎样增加并行度

归约通常有输出范围 X 和归约范围 R。每行求最大值时，X 是行数，R 是行长。若只有 4 行、每行约一百万个元素，让少量程序实例各自处理一整行，会限制可同时工作的线程块数量。

可以把每行拆成 P 段：第一层计算 `[X,P]` 个部分最大值，第二层沿 P 汇总，得到 X 个最终结果。这样增加了独立任务，同时付出部分结果的写读和第二层启动成本。

```text
输入 [X,R]
  ├─ 第 0 段 → partial[:,0]
  ├─ 第 1 段 → partial[:,1]
  └─ ...
部分结果 [X,P] → 沿 P 再归约 → 输出 [X]
```

对最大值、求和等操作，合并规则各不相同；浮点求和换顺序还会改变舍入误差。归约类型、输出数量、输入访问方向和设备规模共同限制方案。

### Lowering 在哪里作决定

[`Reduction`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1400)根据输出元素数、归约元素数、后端能力以及 `split_reductions` 等配置决定拆分。较短的归约或已经拥有足够多独立输出时，可以保留单层；需要增加并行度时，调用 choices 中的 split-factor 策略并建立部分结果。

这一选择会在 `ir_pre_fusion.txt` 中留下两层计算。每一层内部再采用多大的块、循环多少次，由代码生成决定。

已有 [U2 split 参考 IR](../../../../../examples/pytorch-compiler/inductor/reduction/results/split/ir_pre_fusion.txt)使用 `[4,1048576]` 的行最大值，禁用 cooperative reduction 以观察普通分层路径。`split` 有两个 kernel，`unsplit` 有一个；它们使用同一输入和数值检查。

```bash
python examples/pytorch-compiler/inductor/reduction/observe.py split unsplit
```

先对照 split/unsplit 的中间形状，计算部分结果占多少字节；再比较耗时。已有单次测量只显示小幅差别，性能判断应重复运行并保留设备状态相近的多轮结果。

## 4.6 算子实现选择与自动调优

### 从计算含义到可执行实现

同一个算子的数学含义确定后，仍可能有多种执行方式：调用设备库、生成专门的 kernel，或由多个较小操作组合实现。**算子实现选择决定采用哪条路径；自动调优通过测量比较可用候选的执行成本。** 矩阵乘、卷积等计算常使用这套机制，具体候选由各算子的 Lowering 准备。

选择过程有四步：先读取输入形状、dtype、设备、布局与精度要求；再筛选满足条件且已启用的实现；随后利用缓存、启发式或实测结果确定方案；最后把所选调用或模板交给后续编译。模板的分块尺寸、warp 数、流水级数等参数还可以产生多个配置候选。

候选越丰富，越有机会找到适合当前输入的实现，同时会增加生成、编译和测量的时间。调优缓存用于复用已有选择；默认配置则可以限制搜索范围，让编译成本与预期调用次数相匹配。

### GEMM 的候选构造与选择

同一 `aten.mm` 可以调用 ATen 的设备库路径，也可以使用 Triton/CUTLASS 等模板。模板还带有 tile、warp 数、流水级数等参数。选择实现需要同时检查合法性与成本：

- dtype、device 和布局是否满足实现要求。
- 尺寸、对齐和精度配置是否支持对应路径。
- 当前配置开放了哪些后端与候选。
- 编译和测量候选的成本，能否被后续调用摊薄。

[`tuned_mm`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/kernel/mm.py#L327)读取矩阵尺寸与布局，准备符合条件的候选。该版本还具有小矩阵分解和可选 native matmul 等路径，具体由条件筛选。`autotune_select_algorithm` 再处理候选数量、缓存与测量；只有一个可用实现时，选择也随之确定。

比较的单位要覆盖完整调用成本。一个单独 mm 更快的库实现，接上 bias 与激活后，可能输给能够直接计算整个 epilogue 的模板。启用相应机制时，算法选择器把多个实现放入 `MultiTemplateBuffer`，由 Scheduler 带着后继计算再作比较。

```text
GraphLowering：合法库/模板候选 + 输入布局
    ↓
Scheduler 的模板融合路径：检查后继能否进入 epilogue，比较组合成本
    ↓
Codegen：生成选定模板及参数，编译成可调用 kernel
```

### 当前设备上的对照

RTX 4060 Laptop 有 24 个 SM。默认配置下这个 GEMM 案例走库调用。打开 GEMM 自动调优后，Triton 模板候选还会经过 `is_big_gpu` 的至少 68 个 SM 筛选。实验的 `template_*` 模式开启调优、在进程内覆盖这项设备门槛，并把候选限定为 Triton，展示模板生成和 epilogue 的变化。

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py gemm_default
python examples/pytorch-compiler/inductor/stages/gpu.py template_separate
python examples/pytorch-compiler/inductor/stages/gpu.py template_fused
```

源码入口为 [`use_triton_template`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/utils.py#L1919)和 [`autotune_select_algorithm`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/select_algorithm.py#L6093)。观察日志中的候选及 `ir_pre_fusion.txt` 中的模板节点，后续融合在下一章解释。

将 `--size` 设为 128 和 512，各运行三种模式，保留编译选择、数值比较和多轮耗时。分别说明“可用候选发生变化”和“同一候选集合内选中不同方案”是哪一种情况。

## 4.7 交给 Scheduler 的内容

GraphLowering 结束时，程序已经包含每个结果的元素计算、索引关系、必要存储以及外部或模板实现选择。Scheduler 将运行这些计算体提取读写依赖，再决定哪些计算可以组合、采用什么顺序、哪些中间结果还能消除。

下一章：[Scheduler：调度与组合优化](./05_scheduler.md)。
