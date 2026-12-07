---
order: 9
title: 存储规划与运行集成
updated: 2026-11-30
---

# 存储规划与运行集成

kernel 已经知道怎样计算，但调用它还需要准备指针、安排存储、传入参数，并保持结果在正确的时间内有效。反复调用时，编译器还可以复用已生成的代码、调优选择和 GPU 提交序列。

这一章研究两件事：**程序运行时哪些结果可以共用存储，以及哪些准备工作可以在后续调用中复用。** 前者减少分配和存储占用，后者减少编译、调优与主机发射开销。

## 7.1 从调度结果到一次调用

Scheduler 提供节点次序、最后使用位置和共享存储关系。代码生成一边输出 kernel，一边向 wrapper 记录分配、释放、复用和调用。存储规划再整理这些记录，最后形成宿主代码。

```text
Scheduler 的顺序与活跃期
    ↓
wrapper 记录：准备 buffer → 调用 kernel/库 → 释放或保留结果
    ↓ 普通复用规划；启用时进一步组织内存池
生成的宿主代码 + kernel 源码
    ↓ 编译、装载、配置选择；可读取相应缓存
可调用的后端函数
    ↓ AOT 包装输入修改、输出别名和训练保存值
    ↓ 满足条件时接入 CUDA Graphs 捕获/重放
用户调用 → 用本次输入计算 → 返回结果
```

编译期生成的 `empty_strided_cuda`、库调用和 `.run(...)` 是运行程序的语句。执行到这些语句时，才会取得实际存储并提交计算。部分编译和调优可以在准备程序时完成，也可能推迟到首次使用；缓存命中则复用对应产物。

## 7.2 buffer 复用

### 活跃期决定两份结果能否共用空间

两份数值不同的中间结果，如果不会同时被需要，就可以先后占用同一块存储。考虑连续三次矩阵乘：

```python
a = x @ w
b = a @ w
c = b @ w
return c
```

计算 b 时必须同时保留 a 和 b；b 完成后，a 的最后一次使用结束。计算 c 时可以复用 a 的存储，因为输入是 b 和 w，旧 a 已经没有使用者。

```text
时间          第一次 mm      第二次 mm      第三次 mm
存储 S0          a  ─────────→ 使用结束 ─────── c
存储 S1                         b ───────────→ 使用结束
```

当前 `reuse` 案例的真实 wrapper 主干为：

```python
buf0 = empty_strided_cuda((256, 256), (256, 1), torch.float16)
extern_kernels.mm(x, w, out=buf0)
buf1 = empty_strided_cuda((256, 256), (256, 1), torch.float16)
extern_kernels.mm(buf0, w, out=buf1)
buf2 = buf0
del buf0
extern_kernels.mm(buf1, w, out=buf2)
return (buf2,)
```

`buf2 = buf0` 创建另一个引用，把同一存储用于新结果。若函数同时返回 a，a 的活跃期延长到函数返回，第三次 mm 就要使用另一份存储。

### 除了寿命，还要检查什么

可复用存储需要容纳新结果，并满足 dtype、布局、对齐和别名要求。输入、常量以及仍有外部使用者的值受到保护；明确允许转移存储使用权的特殊输入路径另有约定。

[`WrapperCodeGen.memory_plan_reuse`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L2683)遍历分配与释放记录，用可复用集合安排后续分配；[`can_reuse`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L4569)排除输入、常量和受保护 buffer 等来源。具体分配记录再检查兼容条件。

kernel 内原地复用和两个独立计算之间的存储复用也有区别。前者还要求读写次序安全，例如逐元素读旧值再写同位置；矩阵乘在计算过程中反复读取输入，通常要保持输入与输出分离。

<a id="source-decision"></a>

### 从释放记录找到下一次分配

`memory_plan_reuse` 按 wrapper 记录的顺序处理每一行。准备新结果由 `AllocateLine` 表达，旧结果最后一次使用后的释放由 `FreeIfNotReusedLine` 表达。每行的 `plan` 方法接收同一个 `MemoryPlanningState`：其中的候选表保存已经结束使用、可能交给后续分配的旧 buffer。

```text
FreeIfNotReusedLine.plan：旧 buffer 满足条件 → 加入候选表
    ↓
AllocateLine.plan：新分配寻找兼容候选 → 检查复用后的峰值
    ↓
ReuseLine：生成新名称对旧存储的引用
```

**什么时候加入候选表？** [`FreeIfNotReusedLine.plan`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L1162)先排除输出会别名输入的特殊节点和 MultiOutputLayout，处理已删除的 buffer；普通 buffer 在开启复用时执行：

```python
key = buffer_reuse_key(self.node)
state.push(key, self)
```

候选的 key 来自 [`buffer_reuse_key`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L152)，包含 device、dtype、分配所需的元素数表达式、对齐标记、执行流和 memory pool。同样是 256×256 的 FP16 buffer，若执行流不同，也进入不同候选组。符号大小比较的是化简后的表达式，两个动态维度偶然具有相同估计值时仍各自保留。

**新分配怎样使用候选？** [`AllocateLine.plan`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L1075)的普通复用分支为：

```python
key = buffer_reuse_key(self.node)
if config.allow_buffer_reuse and key in state:
    free_line = state.pop(key)
    size = V.graph.sizevars.optimization_hint(
        V.graph.get_allocation_storage_size(self.node), fallback=0
    ) * get_dtype_size(self.node.get_dtype())
    if self.should_reuse_buffer(free_line, size):
        free_line.is_reused = True
        self.wrapper.estimate_peak.update_peak_between(free_line, self)
        return ReuseLine(self.wrapper, free_line.node, self.node)
    else:
        state.push(key, free_line)
        return self
```

key 相同才会取出候选。这里还要检查峰值，因为编译器若决定把旧分配保留到未来的复用点，它在中间那段时间也继续占据空间。

[`should_reuse_buffer`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py#L1044)对紧接着的调度节点直接接受；相隔更远时，把旧分配大小加到中间区间的估计峰值上，要求新的峰值不超过原整体估计。拒绝时把候选放回表中，新结果继续采用独立分配记录。

将三次矩阵乘的真实 wrapper 代入，a、b、c 分别对应 buf0、buf1、buf2：

| 处理到的记录 | 可复用候选 | 决定 |
|---|---|---|
| 为 a 分配 | 空 | 创建 buf0 |
| 为 b 分配 | a 正在作为本次 mm 的输入，还没结束使用 | 创建 buf1 |
| b 算完，释放 a | 加入 buf0 的释放记录 | 候选表获得一块兼容存储 |
| 为 c 分配 | buf0 与 c 的 key 相同，释放和分配属于相邻调度节点 | 把分配换成 `ReuseLine(buf0, buf2)` |

被选中的释放记录设置 `is_reused=True`，原位置的释放语句随之取消。生成代码在新的使用点输出 `buf2 = buf0`，然后删除旧名称；这样存储仍在，新计算使用的是 buf2。

若同时返回 a，wrapper 会保留它到函数返回，候选表在为 c 分配时就没有这条释放记录。沿这个变化可以直接解释 `live` 案例为什么增加一份存储，而不用从分配峰值反推源码。

### 对照任务

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py reuse
python examples/pytorch-compiler/inductor/stages/gpu.py no_reuse
python examples/pytorch-compiler/inductor/stages/gpu.py live
```

`no_reuse` 关闭编译器的两项 buffer 复用选项，`live` 额外返回 a。查看 wrapper 的分配、`del`、别名和返回语句，画出每份中间结果的寿命。再在源码中定位三处：候选入表、`is_reused` 的赋值、释放语句的生成条件；分别说明它们如何共同产生 `buf2 = buf0`。

本机 `reuse` 与 `no_reuse` 的增量分配峰值都为 262,144 字节：关闭编译器复用后，wrapper 在新分配前释放了旧引用，运行时 allocator 仍能回收空间。`live` 的峰值为 393,216 字节，因为 a、b、c 在第三次矩阵乘期间同时需要。两层复用要通过 wrapper 和分配统计一起分析。

## 7.3 内存池规划

### 从复用整块 buffer 到安排池内区间

普通复用常把后续结果放进一份兼容的旧分配。内存池规划把多个 buffer 放进一个或几个较大的分配中，为各自安排字节偏移和活跃区间。

两个同时活跃的 buffer 需要不重叠的空间；两个活跃期分离的 buffer 可以使用同一区间。规划器还要考虑对齐、大小和输出寿命，尽量减少池大小和空间碎片。

[`MemoryPlanner.plan`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/memory_planning.py#L675)依次整理已移除的 buffer、建立共享存储组、计算活跃区间、安排组到池中，并标记第一次与最后一次使用。

```text
分配/释放记录
    ↓ 将共享同一存储的名称组成 BufferGroup
    ↓ 计算每组的活跃区间与大小
    ↓ 同时活跃：空间分开；寿命分离：时间上复用
池大小、字节偏移与取视图代码
```

### 一次真实的池布局

三次矩阵乘开启 `memory_planning=True, memory_pool="combined"` 后，实际代码包含：

```python
pool0 = empty_strided_cuda((262144,), (1,), torch.uint8)
buf0 = alloc_from_pool(pool0, 131072, torch.float16, (256, 256), (256, 1))
buf1 = alloc_from_pool(pool0,      0, torch.float16, (256, 256), (256, 1))
buf2 = buf0
```

每个矩阵需要 `256×256×2 = 131072` 字节。buf0 和 buf1 同时活跃，占据不同半区；buf2 在 buf0 的旧值使用完后复用上半区。

`combined` 把输出与中间值放在同一池中。只要返回的输出还引用这个池，池的底层分配就继续存活，可能连带保留已无用的部分。`intermediates` 让中间值共池、输出独立分配，则可以在返回后释放中间池。具体选择要权衡调用开销、峰值和输出寿命。

当前 wrapper 仅在推理且开启该配置时进入这条池规划路径；训练使用另一条复用规划。这项分支可在 `run_wrapper_ir_passes` 中核对。

### 编译器池与 CUDA allocator

编译器根据已知图的活跃期安排池内偏移；CUDA allocator 管理运行时从设备取得和缓存的内存块。代码中的一次池分配仍由 allocator 提供。`memory_allocated` 反映当前张量占用，`memory_reserved` 还包括 allocator 保留的块；它们分别回答不同问题。

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py pool
```

将脚本的 `memory_pool` 从 `combined` 改为 `intermediates`，比较输出是否仍引用中间池、分配次数和峰值。先根据返回值寿命预测，再查看 wrapper；保存本次选项和结果目录。

## 7.4 编译缓存与调优缓存

### 分层保存已经完成的工作

反复调用同一模型时，可以复用不同层次的准备结果：

| 层次 | 保存什么 | 复用时仍需做什么 |
|---|---|---|
| Dynamo 的进程内缓存 | 满足 guards 的已编译图版本 | 检查条件，执行该版本 |
| Inductor FX 图缓存 | 图对应的编译结果及相关记录 | 检查约束、装载并接入本次进程 |
| kernel/代码缓存 | 已生成、编译的代码或二进制 | 装载、传参、执行 |
| 调优缓存 | 某组候选中选出的配置 | 使用选中配置执行本次数据 |

缓存键要反映会改变程序或选择的信息，包括图、输入元数据和符号约束、配置、版本与目标设备等。普通张量输入的数据值在调用时传入；被当作编译期常量的内容则按相应常量规则参与缓存与失效判断。

[`FxGraphCache`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codecache.py#L2001)处理图级结果，`compiled_fx_graph_hash` 组织相关键。调优结果由 [`AutotuneCache`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/autotune_cache.py#L121)保存；读取时会核对候选配置哈希等信息，避免把旧集合的选择直接套在新集合上。

### 用独立进程区分缓存层次

[cache.py](../../../../../examples/pytorch-compiler/inductor/stages/cache.py)连续启动四个新进程，使用一个新建的隔离缓存目录：

```bash
python examples/pytorch-compiler/inductor/stages/cache.py
```

| 进程 | 条件 | 需要观察的证据 |
|---|---|---|
| cold | 空实验缓存，固定输入长度 | `fxgraph_cache_miss`，产生代码和调优记录 |
| graph_cache | 同图、同元数据、共享目录 | `fxgraph_cache_hit`，装载缓存产物 |
| kernel_cache | 关闭 FX 图缓存，保留底层缓存 | 再做图编译，观察底层代码和调优记录复用 |
| changed_shape | 固定形状模式下改变长度 | 新图缓存 miss，形成新结果 |

每个进程还使用不同输入数值执行第二次，比较正确性。当前实测中，第一、第四个进程出现图缓存 miss，第二个命中；首次调用分别约 2.67、1.05、1.16、1.54 秒。这包含各新进程内的前端处理、缓存检查和装载等工作，适合说明启动路径差别。steady-state kernel 性能使用预热后的多轮计时另外测量。

报告的 `autotune_cache_reads` 直接记录调优缓存读取是否命中，`autotune_records` 保存 `*.best_config` 的具体内容。第 ⑥ 章为了观察搜索，主动关闭了这一层缓存；日常运行通常让它保留已完成的选择。

**任务：** 找到 `graph_cache.json` 的命中计数，比较 cold 和 changed_shape 对应的元数据。然后把程序改成 `sin(x)-cos(x)`，使用新的实验输出目录重新运行；解释代码变化为什么影响可复用对象。

## 7.5 CUDA Graphs：复用 GPU 提交序列

### 把多次主机提交收集为一张执行图

普通 wrapper 依次调用多个 kernel，每次调用都经过主机侧调度和驱动提交。CUDA Graphs 先记录这组 GPU 工作及其依赖，后续通过一次图重放提交同样的序列。

```text
普通调用：CPU launch A → launch B → launch C
GPU：          A ───────── B ───────── C

捕获后：CPU graph replay
GPU：          A ───────── B ───────── C
```

计算仍然使用本次数据重新执行。减少的是重复构造和提交这组工作的主机成本。多个很小的 kernel、频繁调用的路径尤其值得检查这部分开销。[官方 CUDA Graph Trees 文档](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)介绍了捕获、固定地址和调用路径管理。

### 固定地址怎样接收新数据

捕获记录包含 kernel 参数和地址。后续传入的新张量可能有不同地址，因此包装层需要为适用输入准备地址稳定的存储，并把本次数据复制进去；可保持稳定的参数或受管理输入可以采用相应复用方式。

输出和中间值也会参与捕获时的分配。旧输出仍被用户保留时，它的空间继续活跃；新调用不能随意覆盖这份可见结果。CUDA Graph Trees 据调用路径和活跃输出管理捕获节点、池状态与重放条件；遇到新的形状、路径或不兼容状态时，可能创建新记录。

这带来明确的成本：首次预热/捕获、输入复制、私有池占用及运行包装的检查。对较大的计算，主机提交只占很小比例；对短小路径，这些额外工作也可能抵消省下的提交成本。

### 用实际调用确认采用了什么路径

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py reuse
python examples/pytorch-compiler/inductor/stages/gpu.py cudagraph
```

两者都是三次矩阵乘，后者开启 `triton.cudagraphs`。`report.json` 记录 profiler 中的 launch 事件；本次后者出现 `cudaGraphLaunch`，说明运行包装使用了图重放。

本机这组小实验中，CUDA Graphs 的三轮中位调用时间约 0.032–0.036 ms，普通路径约 0.024 ms，尚未体现加速。分析下一组形状时，应同时查看 CPU 提交间隙、GPU 计算时间、输入复制和调用包装成本。

报告中的增量分配峰值也需要结合捕获阶段理解：CUDA Graphs 在预热/捕获时已经保留了池，后续重放期间的分配增量可以为零。若要比较总显存，应连同预热后的常驻分配及 reserved 内存一起记录。

### 任务

在 `chain` 中把矩阵乘次数增加到六次，保持两种模式使用相同计算，先比较数值，再观察 launch 事件与耗时。循环中如果保留前一次输出供后面使用，应明确它的寿命；`torch.compiler.cudagraph_mark_step_begin()` 用于标记真实迭代边界，不能替代输出寿命管理。

源码阅读从 [`cudagraph_trees.py`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/cudagraph_trees.py) 的 `CUDAGraphTreeManager` 和 `CUDAGraphNode` 开始，分别对应选择/管理路径与一次具体记录。沿输入地址检查、输入复制和重放调用各追一条分支即可。

## 7.6 把七个阶段连起来

七个阶段逐步把张量计算图变成可调用的程序。每个阶段都接收前面的表示，补充一类执行决定，再把结果交给后续处理：

| 阶段 | 完成的工作 | 交给后续的内容 |
|---|---|---|
| ① Pre-grad | 规范化高层调用，改写适用的操作组合 | 整理后的高层 FX 图 |
| ② AOT / Joint graph | 处理修改与别名语义、分解和图优化；训练时决定保存与重算并划分前反向 | 推理图，或分别交给后端的前向图与反向图，以及调用包装所需信息 |
| ③ Post-grad | 改善图上顺序，清理冗余，替换子图，恢复适用的原地更新 | 供 Lowering 处理的 FX 图 |
| ④ GraphLowering | 建立元素计算与下标映射，选择存储、布局、归约分层和算子实现 | 计算 buffer、视图、外部调用或模板候选的 IR |
| ⑤ Scheduler | 提取读写依赖，决定融合分组，调整循环和合法执行顺序，分析最后使用位置 | 有序的节点与融合组、循环关系、选定的模板和存储使用信息 |
| ⑥ Codegen | 把计算范围映射到执行单元，生成索引、mask、归约和调用代码，选择配置 | kernel 实现与宿主调用代码 |
| ⑦ 存储与运行 | 在生成 wrapper 时安排分配和复用，再完成编译装载、缓存及执行包装 | 接收实际输入并返回结果的可调用程序 |

**Scheduler 的通用任务是把已有计算组织成满足依赖、便于高效执行的计划。** 对逐元素运算、归约和外部调用，它都需要判断先后关系、组合机会以及中间结果的使用寿命。融合减少 kernel 启动和中间读写，循环变换改善计算与访问的组织，执行顺序调整影响同时活跃的数据量。图中出现可融合的矩阵乘模板时，epilogue 融合才作为其中一种具体策略参与选择。

这些决定还会跨阶段落实：Scheduler 给出的最后使用位置支持 wrapper 复用存储，融合组则由 Codegen 生成具体指令和调用；模板候选也可能在结合后继计算时继续比较成本。各章按职责组织，实际调用过程中会相互配合。

下一次分析性能时，可以先指出时间或存储消耗来自哪项工作，再沿[流程图](./pipeline.md#map)找到对应阶段。图、循环 IR、生成代码和运行测量提供了逐步缩小范围的证据。

后续综合实践可沿用[专题入口](./index.md#gemm-plan)中的 GEMM epilogue 或训练存储案例，把一个优化判断的修改、语义检查与性能测量连成完整过程。动态形状、量化、通信重叠等扩展仍按[覆盖表](./coverage.md)继续展开。
