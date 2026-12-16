---
order: 8
title: Kernel 生成与调优
updated: 2026-11-29
---

# Kernel 生成与调优

Scheduler 决定了哪些计算放在同一组，以及组之间怎样执行。代码生成继续决定：**这一组由多少程序实例处理，每个实例负责哪些元素，如何计算地址、处理边界，以及采用哪组启动参数。**

这些决定直接影响访存是否连续、GPU 是否有足够的并行任务、寄存器是否容得下中间值，以及归约需要怎样通信。本章沿 Inductor 生成 Triton kernel 的路径展开，并把分块、索引化简、CSE、归约组织和参数调优分别讲清楚。

## 6.1 从融合组到 kernel

代码生成读取组内节点的计算范围与依赖，选定迭代维度，构造符号索引，再用后端的 `ops` 处理器执行计算体。`ops.load` 生成加载表达式，标量操作生成相应代码，归约调用归约实现。wrapper 则安排参数、grid 和调用次序。

```text
有序融合组：计算体、范围、布局和依赖
    ↓ 选择迭代维度与 tiling
    ↓ 构造 program_id、块内坐标、地址和 mask
    ↓ 解释计算体，化简索引、复用相同表达式
    ↓ 组织逐元素计算 / persistent 或 looped 归约
Triton 源码 + 配置候选 + wrapper 调用
    ↓ 编译候选、获取资源信息、测量并保存选择
可启动的 kernel
```

Inductor 负责这里的计算组织和 Triton 程序。Triton 编译器继续把它转换成更低层 IR、GPU 指令和机器码，并处理线程布局、指令调度等后端决定。

## 6.2 迭代映射与分块选择

### 把逻辑工作分给程序实例

最简单的逐元素操作有 N 个输出。若每个实例负责 B 个元素，实例 p 处理 `[pB, pB+B)`：

```python
index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
valid = index < N
x = tl.load(x_ptr + index, valid, other=0)
tl.store(out_ptr + index, x * 2, valid)
```

B 较大时，实例数变少，每个实例处理更多数据；资源占用和尾部浪费也可能增加。B 较小时，独立实例更多，但每个实例的固定组织成本占比更高。`num_warps` 决定实例内采用多少 warp，Triton 再据此分配元素和线程。

### 多维映射服务什么访问

若一组操作处理 `[M,N]`，输入有的行连续、有的经转置后列连续，单一展平维度可能让某些读取跨很大步长。二维 tile 可以保留两个坐标，让后端根据各输入 stride 选择更有利的访问和数据交换方案。

以 A 的读取地址 `i*N+j` 为例，相邻 j 对应连续元素。转置视图的地址关系换成 `j*M+i` 时，相邻 i 才连续。多个输入具有不同连续方向时，选择需要比较各方向涉及的读取量、输出写入和额外索引成本。

[`SIMDScheduling.select_tiling`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/simd.py#L4743)从节点的读写和范围生成候选，利用 stride-1 访问及相应配置评分。归约维度、模板和 native matmul 等路径也会施加约束。

这里有两层参数：tiling 先决定以哪些逻辑维度组织 kernel，随后 `XBLOCK`、`YBLOCK`、`R0_BLOCK` 等参数决定每个维度一次覆盖多少元素。改变 block 大小是在既有组织下调整工作量；改变 tiling 则可能改变整个索引结构。

### 观察任务

对照[转置消费案例的生成代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/output_code.py)，标出二维坐标各自的范围，以及每个输入的连续方向。再对照下一节行归约的 `xindex` 与 `r0_index`：前者选择输出行，后者选择同一行内参与归约的元素。

## 6.3 索引化简与公共表达式消除

### 利用范围消去除法和取模

视图、展平和重新分块会叠出除法、取模和乘加。例如二维坐标 `(i,j)` 被展平成 `p=16*i+j` 后，又还原行列：

```text
row = p // 16
col = p % 16
```

已知 `0≤j<16`，就可以推出 `row=i`、`col=j`。当 j 的范围扩到 `0≤j<17`，j=16 会跨到下一行，化简条件随之改变。

[`SizeVarAllocator`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/sizevars.py#L251)把尺寸关系、符号替换与变量范围用于索引推理。`simplify_with_ranges` 根据迭代范围简化表达式，并缓存计算结果；需要对动态输入附加条件的推理还会通过符号环境和 guards 约束调用。

实际 CPU 实验输出如下，`i` 的范围为 `[0,4)`：

| j 的范围 | `(16*i+j)//16` | `(16*i+j)%16` |
|---|---|---|
| `[0,16)` | `i` | `j` |
| `[0,17)` | 保留 `i+j//16` | 保留 `j%16` |

```bash
python examples/pytorch-compiler/inductor/stages/codegen.py index
```

[codegen.py](../../../../../examples/pytorch-compiler/inductor/stages/codegen.py)调用真实化简器，并枚举给定范围内的整数检查前后表达式。将范围改成 `[0,8)`、`[0,32)`，先推导再核对。这个实验在 CPU 上即可运行。

### 同一表达式为什么只生成一次

融合之后，多条计算可能使用相同地址、加载或中间算术。CSE 将已生成表达式映射到临时变量，后续遇到相同表达式时直接返回该变量：

```python
# 需要两个结果的元素计算示意
v = load(x, i)
s = sin(v)
out1 = s + 1
out2 = s * 2
```

[`CSE.generate`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/common.py#L2138)查询表达式缓存，命中就复用临时变量；新表达式才输出赋值代码。读取还涉及 store 转发、mask 和缓存失效：写入可能改变旧加载的值，控制条件也会限制一个临时值能在哪些位置使用。

索引化简为 CSE 创造机会。两个地址表达式经过规范化变成相同形式，后续更容易识别共同读取。这条链省的是 kernel 内的地址计算、重复运算或加载；它发生在已经决定的融合组中。

**推演题：** 第一次读取 x[i] 后执行 `store(x,i,new)`，第二次读取 x[i] 应使用哪个值？若第二次读取 x[i+1]，哪些范围或别名信息才允许继续复用前面的表达式？

<a id="reduction"></a>

## 6.4 persistent 与 looped 归约

### 两种实例内组织

persistent reduction 为一个实例负责的归约范围一次建立计算块，在块内完成归约。looped reduction 每次读取归约范围的一段，循环更新部分结果，最后合并。

这两个名字描述当前 Inductor 的归约组织。persistent 路径通常仍有许多程序实例；每个实例是否一次容纳全部归约范围，是这里的主要区别。

对 `[4096,1000]` 的行最大值，参考代码为每行建立 1024 个位置，尾部 24 个位置用 mask 排除：

```python
row = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
col = tl.arange(0, 1024)[None, :]
valid = col < 1000
v = tl.load(x_ptr + row * 1000 + col, valid, other=0)
v = tl.where(valid, v, float("-inf"))
answer = tl.max(v, axis=1)
```

最大值归约的无效元素使用负无穷，才能保持有效范围内的最大值。mask 同时约束真实加载，保证访问范围。

### 行变长后如何控制资源

当行长变为 8193，把整行一次表示成向量会扩大活跃值和线程协作需求。looped 方案采用较小的 `R0_BLOCK`：

```python
acc = tl.full([XBLOCK, R0_BLOCK], float("-inf"), tl.float32)
for start in range(0, R, R0_BLOCK):
    col = start + tl.arange(0, R0_BLOCK)[None, :]
    valid = col < R
    v = tl.load(x_ptr + row * R + col, valid, other=0)
    acc = tl.where(valid, tl.maximum(acc, v), acc)
answer = tl.max(acc, axis=1)
```

每个 lane 的 acc 汇总多轮对应位置，循环结束后再沿 lane 维归约。这样控制块大小，却增加循环、地址更新和部分结果维护。

选择依据包括归约长度、输出数量、内存访问方向、操作类型和后端能力。[`should_use_persistent_reduction`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L442)从特征和配置决定初始形式；当前 inner reduction 的常见初始阈值为 1024，后续还会结合特征继续判断。该阈值是版本和路径相关的启发式。

### 和分层归约怎样配合

第 ④ 章的 split reduction 把一个大归约拆成多个部分结果及最后汇总，增加实例间并行度。本节的 looped/persistent 决定每个实例内部怎样处理自己负责的范围。一个分层方案可以第一层采用 looped，最后汇总采用 persistent。

已有 [U2 生成结果](../../../../../examples/pytorch-compiler/inductor/reduction/results/report.json)恰好包含这三种情况：1000 长度的 persistent、8193 长度的 looped、少量超长行的两层组合。

### 资源与耗时对照

```bash
python examples/pytorch-compiler/inductor/stages/codegen.py reduction
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --looped
```

两次都是 `[4096,1000]` 行最大值，第二次关闭 persistent。报告同时记录实际配置、寄存器数、spill 和 shared-memory 字节数，再记录三轮耗时。

本次默认 persistent 使用 42 个寄存器/线程、0 B shared memory；同形状 looped 使用 18 个寄存器/线程、64 B shared memory，两者 spill 都为 0。前者一次持有较多行内值，后者分块累积并采用更多 warp，归约协作使用了少量共享内存。完整配置和三轮调用时间见[阶段参考结果](./reference_results.md#stage-results)。

更大块可能减少循环，却增加每线程寄存器需求；寄存器压力可能减少驻留块，甚至引发 spill。更多 warp 可以增加并行工作，也改变归约通信和每 SM 可容纳的实例数。用这些实际资源解释测量差异，比只看循环有没有消失更具体。

<a id="autotune"></a>

## 6.5 配置搜索与调优缓存

### 编译器先缩小搜索空间

同一份归约源码可以用不同的 `XBLOCK`、`R0_BLOCK`、`num_warps` 编译。完全枚举所有组合成本很高，因此 Inductor 先根据尺寸、归约方向和设备生成少量候选，过滤不合理组合，再交给 Triton 编译。

```text
尺寸/方向/设备信息
    ↓ reduction 或 persistent_reduction 生成配置
合法候选 → 编译 → 得到寄存器、spill、shared-memory 等信息
    ↓ 过滤超资源或不合适候选
测量实际输入下的候选执行 → 选择较快配置 → 保存选择
```

入口位于 [`reduction`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/triton_heuristics.py#L4693)和 [`persistent_reduction`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/triton_heuristics.py#L4816)。它们通过注册表调用[具体配置启发式](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/heuristics/triton_codegen/reduction.py#L182)。代码生成选择了归约形式之后，这两个入口处理该形式的候选配置。

<a id="source-decision"></a>

### 一个具体形状怎样得到候选配置

输入 `[4096,1000]` 的行最大值采用 persistent 组织时，配置函数收到 `size_hints={"x":4096,"r0_":1024}`。x 表示独立输出行数，r0_ 是向上取整后的归约范围提示；真实行长仍为 1000，生成代码用 mask 限定有效位置。

[`ReductionHeuristic.get_persistent_configs`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/heuristics/triton_codegen/reduction.py#L330)先向 `_persistent_xblock_vals()` 取得 `[1,8,32,128]`。这些数表示一个程序实例同时处理多少行。对于只有 x 和一个归约维度的路径，源码构造配置的主体为：

```python
configs = [
    triton_config_reduction(
        size_hints,
        xblock,
        rnumel,
        register_intensive=True,
        reduction_hint=reduction_hint,
        warp_size=warp_size,
    )
    for xblock in xblock_vals
    if xblock == 1
    or (rnumel * xblock <= MAX_PERSISTENT_BLOCK_NUMEL and xblock <= xnumel)
]
```

该版本把 `MAX_PERSISTENT_BLOCK_NUMEL` 设为 4096，限制一个实例展开的元素数，从而控制寄存器压力和编译规模。这个值是编译器的筛选预算；实际寄存器用量还要通过 Triton 编译取得。XBLOCK=1 留作基本候选，其余值还要求不超过输出行数。

代入 `xnumel=4096, rnumel=1024`：

| 提议的 XBLOCK | 实例展开的元素数 | 判断 | 是否进入 configs |
|---:|---:|---|---|
| 1 | 1024 | 基本候选 | 是 |
| 8 | 8192 | 超过 4096 | 否 |
| 32 | 32768 | 超过 4096 | 否 |
| 128 | 131072 | 超过 4096 | 否 |

之后还要看是否开启搜索。开启 max-autotune 时，保留这个筛选结果；关闭搜索时，连续行归约会进入默认启发式。对当前尺寸，`rnumel <= 1024` 且 `xnumel // 8 >= 128`，进入 [`_persistent_inner_config`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/heuristics/triton_codegen/reduction.py#L505)：

```python
x_block = min(1024 // rnumel, 8)
return [
    triton_config_reduction(
        size_hints,
        x_block,
        rnumel,
        register_intensive=True,
        num_warps=1,
        min_num_warps=1,
        reduction_hint=reduction_hint,
        warp_size=warp_size,
    )
]
```

这里代入得到 XBLOCK=1，并显式选择一个 warp。开启搜索时则使用前一段构造出的配置，本例 warp 数为 8。这解释了已有报告中的变化：打开搜索改变了候选生成路径，但当前形状仍只留下一个配置。

函数最后从 persistent 配置中移除归约块参数：整条归约轴的覆盖范围已经写入生成代码。looped 形式仍把 `R0_BLOCK` 留作可调参数，用它控制每次循环处理多少元素。

**读码题：** 保持输出行数 4096，把 `rnumel` 改为 256，四个提议中哪些会通过上面的筛选？若 `xnumel=2, rnumel=1024`，再加入 XBLOCK=4，哪一项条件会排除它？

### 实测怎样决定最终参数

[`CachingAutotuner.benchmark_all_configs`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/triton_heuristics.py#L1814)逐个启动候选、记录时间。`autotune_to_one_config` 根据结果保留选择；启用 coordinate-descent 等策略时，还可以围绕候选进一步搜索。

实验脚本临时记录这次调用返回的真实配置和时延，并使用隔离的编译缓存、关闭调优结果缓存，让候选测量可见。部分形状可能只剩一个合法候选，这时报告重点是配置和编译资源，未发生多候选竞争。

候选测量有三个成本：编译多个实现、执行基准测试、保存和查找结果。调用次数很多时，这些开销可以被较快的 steady-state kernel 摊薄；只执行一次的小计算则可能更适合较少搜索。缓存保留的是代码或已选参数，后续输入数据仍要计算。

### 对照不同归约形式的实测结果

两次 `[4096,1000]` 的报告分别记录了上面的默认配置和开启搜索后的配置。

将列数改为 3001 后，代码采用 looped 形式，实测到以下六个候选。这里的时延来自 autotuner 对候选 kernel 的测量，wrapper 调用计时另存为 `median_ms_samples`：

| XBLOCK | R0_BLOCK | warp 数 | 每线程寄存器数 | shared-memory 字节数 | 候选时延 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 16 | 20 | 64 | 0.2652 |
| 16 | 32 | 2 | 37 | 64 | 0.2591 |
| 64 | 64 | 2 | 148 | 256 | 0.2406 |
| 8 | 512 | 4 | 62 | 128 | 0.2437 |
| 64 | 4 | 8 | 16 | 256 | 0.7148 |
| 8 | 256 | 4 | 40 | 128 | 0.2499 |

本次选择 `64×64, 2 warps`，所有候选的 spill 数均为 0。`R0_BLOCK=4` 虽然寄存器少，却需要很多轮小块读取和累加，耗时较大；寄存器较多的 `64×64` 在这一轮更快。前两名相差较小，复测时仍可能换位。

```bash
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --cols 3001 --autotune
```

可选对照：把列数从 3001 改为 4096，先预测尾部 mask 怎样改变，再运行。也可以观察短行开启搜索的结果：

```bash
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --autotune
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --cols 4096 --autotune
```

先预测 persistent/looped 形式及尾部 mask，再核对生成代码。选择两个候选，结合 `XBLOCK`、`R0_BLOCK`、warp 数和寄存器数解释它们各自的优缺点。测量接近时保留这种接近程度，重复多轮后再判断差别。

### 候选生成的局部修改

对 1024 个位置的归约，XBLOCK=2 和 4 也符合上述元素数预算，但默认提议列表没有这两个值。它们可以减少程序实例数量，同时让单个实例保留更多数据。可以把它们加入搜索，再让实际测量比较这些成本。

在 [local_policies.py](../../../../../examples/pytorch-compiler/inductor/stages/exercises/local_policies.py) 完成 `persistent_xblocks(defaults)`：保留默认值，加入 2 和 4，返回排序且去重的新列表。运行器只在当前进程替换 `_persistent_xblock_vals`，后面的范围检查、配置构造和 autotuner 都继续使用上游实现。

```bash
python examples/pytorch-compiler/inductor/stages/practice.py configs
```

这一步在 CPU 上调用真实配置生成函数，使用记录的 CUDA 设备信息。查看每组 `size_hints` 对应的列表，解释为什么开启搜索的 `[4096,1024]` 新增了候选，关闭搜索时仍采用默认单配置。

然后在 GPU 上比较原策略和你的策略：

```bash
python examples/pytorch-compiler/inductor/stages/practice.py configs --policy baseline --gpu
python examples/pytorch-compiler/inductor/stages/practice.py configs --gpu
```

两次都会编译 `[4096,1000]` 的行最大值，并检查三组数值。修改后的 `gpu/report.json` 记录候选、寄存器、shared memory 和时延，`gpu/output_code.py` 给出实际 kernel。解释最终选中了哪个 XBLOCK，以及新增配置付出了哪些资源成本。更多候选增加编译和测量工作，是否获得收益由这些记录判断。

## 6.6 从 kernel 到可调用程序

到这里，计算已经落实为 kernel 源码和配置。wrapper 还需要为参数安排存储、传入指针、调用 kernel、处理结果寿命。代码与调优缓存以及 CUDA Graphs 则决定后续调用怎样复用准备工作。

下一章：[存储规划与运行集成](./07_memory_runtime.md)。
