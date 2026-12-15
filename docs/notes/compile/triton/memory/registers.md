---
order: 30
title: 寄存器压力、占用与溢出
---

# 寄存器压力、占用与溢出

矩阵乘的 acc 要跨越整个 K 循环，当前输入片段要留到 MMA 使用，预取又可能提前准备下一组片段。这些值同时存在时，都需要线程局部的保存位置。**寄存器压力研究的是：某个时刻还有多少值必须保留，以及怎样改变它们的产生、使用和释放时机。**

编译器可以把一次转换移到使用处附近，缩短结果的存活时间；也可以用更小的输出块减少累加器。这样做分别付出准备时间变晚、输入复用减少等代价。到了目标代码生成，工具链为局部值分配物理寄存器，放不下的值可能通过 local memory 保存和恢复。

这一过程连接两种观察：TTGIR 中能看见**值为什么长期存活**，编译后的资源和机器码能看见**最终用了多少寄存器、增加了哪些访存**。下面分别沿一次真实指令重排和一组 GEMM 配置走完这两条链。

## 1. 活跃区间与物理分配

### 1.1 什么值需要同时保留

一个值产生后，只要后面还会使用，就处于活跃状态。最后一次使用结束后，它占用的位置就有机会交给其他值。编译器因此关心的是执行路径上的最大重叠量，而不是源文件一共声明了多少个变量。

例如 B 已经从 shared 读成矩阵片段，但 A 还要经过 global load、shared 写入和片段读取：

```text
B 的 local_load ─────────────────────→ dot 使用 B
                  A load → A alloc → A local_load
```

在准备 A 的过程中，B 片段一直活跃。若能把 B 的 local_load 移到 A 片段准备好之后，B 留在 shared 中更久，寄存器片段产生得更晚：

```text
A load → A alloc → A local_load → B local_load → dot
```

这种移动缩短了 B 片段的区间；代价是把 B 的读取延后，减少了提前隐藏这次读取延迟的机会。判断还必须保护存储访问顺序：两次 local_load 之间若有需要保留的写效果，就要检查移动是否允许。

### 1.2 累加器为什么随块大小增长

设一个 program 计算 `64×128` 个 FP32 输出，由 4 个 warp、128 个线程承担。如果这些输出均匀分布且每个只保存一份，那么每线程仅累加器就有：

```text
64 × 128 / 128 = 64
```

个 32 位值。除此之外，还有 A/B 的矩阵片段、指针、循环状态和地址计算临时值。把 BN 改为 64 时，上述累加器份额降到 32；但 program 的输出和输入复用也随之改变。

布局规定逻辑元素的归属，后端再把这些值映射到寄存器。打包、值合并、指令约束和活跃区间都会影响最终数量。下文的 `64×128` 主例最终使用 161 个寄存器/线程，可以据此看到累加器只是其中一部分。

### 1.3 调度为什么会与寄存器压力冲突

把一段程序看成指令依赖图。调度给每条指令安排执行位置，必须让定义先于使用，并保持必要的存储顺序。调度一变，值从定义到最后一次使用的区间也随之改变。用 `Live(t)` 表示位置 t 仍要保留的值，一个粗略的压力模型是：

```text
R_live(t) = Σ ceil(bits(v) / 32),  v ∈ Live(t)
```

其中 `ceil` 表示向上取整，即先把每个值换算为 32 位份额，再对活跃值求和。这个模型适合比较同一程序中“哪些值同时活跃”。真实分配还会处理打包、合并、指令约束和分配粒度，下一节会继续区分它们。

若提前发出下一轮的 load，当前轮计算时就有机会同时等待下一轮数据。这增加了**指令级并行（ILP）**，也延长了预取结果的活跃区间。把 load 推迟到使用前，可以减少局部状态，却可能让计算必须停下来等数据。前面的 B 片段正是这个取舍的一个局部实例。

GPU 还有另一种隐藏等待的方式：让 SM 上其他就绪 warp 发射指令，即**线程级并行（TLP）**。每个线程占用更多寄存器，会减少能够同时驻留的 warp；减少寄存器占用则可能让更多 warp 进入。由此形成一组相互牵制的选择：

| 调整 | 希望获得什么 | 需要同时检查什么 |
|---|---|---|
| 提前读取、加深流水 | 增加同一 warp 可重叠的工作 | 片段活跃期、shared、物理寄存器是否增加 |
| 推迟片段准备 | 缩短局部值的活跃期 | 使用处是否开始等待数据 |
| 减小输出块 | 减少累加器、增加可驻留工作 | 输入复用、CTA 数量、尾部工作 |
| 压低寄存器上限 | 腾出资源给其他 warp | spill 的额外读写和指令 |

因此，优化目标是让执行单元持续获得可执行工作。寄存器数和 occupancy 分别描述资源消耗与驻留能力，必须结合就绪指令和实际瓶颈来解释。[CUDA 执行与延迟隐藏模型](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#multiprocessor-level)

### 1.4 各层分别决定什么

| 层次 | 能改变的内容 | 主要观察对象 |
|---|---|---|
| 算法与配置 | 输出块、流水深度、warp 数、重算方式 | 每个 program 的局部工作量 |
| TTGIR 变换 | 布局转换和 shared 读取的位置、值的区间 | `ReorderInstructions` 前后 IR |
| LLVM/PTX 生成 | 每线程标量、向量与指令依赖 | 虚拟寄存器及其使用 |
| ptxas 与 cubin | 目标指令调度、物理寄存器分配、spill | 资源报告、SASS |
| CUDA 驱动 | 根据 kernel 资源和启动配置计算驻留上限 | 最大可驻留 CTA/warp 数 |

TTGIR 的一个 tensor SSA 值会展开成多个线程局部标量；其中一些地址表达式会在 LLVM 优化中被合并，一些值会被常量折叠，矩阵操作数还需要打包。目标指令选择继续改变活跃区间，ptxas 最后考虑具体指令的寄存器约束和物理分配。因而从 TTGIR 数 SSA 名称只能了解状态的来源；要得到寄存器/线程，必须走到目标资源报告。

这也解释了观察顺序：先定位什么值增加了压力，再检查目标分配的结果；需要判断运行快慢时，最后加入有足够工作量的设备测量。

## 2. ReorderInstructions 怎样缩短片段的区间

### 2.1 从 B 提前准备到 A/B 紧邻使用

固定源码的 [ReorderInstructions.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/ReorderInstructions.cpp)包含数项局部重排。先看与前面时间线对应的一项：将 dot 的 B 片段读取放到 A 片段读取之后。

[输入 `sink_convert_idx_1.mlir`](../../../../../examples/triton/register_pressure/inputs/sink_convert_idx_1.mlir)改编自上游测试。A、B 都是 `32×32`，累加器为 MMA v2 布局。Pass 前，B 的 `%2` 已经是 `opIdx=1` 的线程片段，接着才开始准备 A：

```mlir
%2 = ttg.local_load %1 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
```

后面的 `%3 → %4 → %5` 分别是 A 的 global load、shared 分配并初始化、shared 读取。完整 [before.mlir](../../../../../examples/triton/results/register_pressure/reorder/sink_convert_idx_1/before.mlir)中，顺序为：

```text
B：%0 = tt.load → %1 = ttg.local_alloc → %2 = ttg.local_load
A：%3 = tt.load → %4 = ttg.local_alloc → %5 = ttg.local_load
dot(%5, %2, 初始累加器)
```

运行 `--tritongpu-reorder-instructions` 后，[after.mlir](../../../../../examples/triton/results/register_pressure/reorder/sink_convert_idx_1/after.mlir)的末三步变成：

```mlir
%4 = ttg.local_load %3 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
%5 = ttg.local_load %1 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
%6 = tt.dot %4, %5, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
```

SSA 编号随打印顺序改变，B 的 shared 对象仍为 `%1`。关键变化是 B 的 `local_load` 越过 A 的准备过程，紧接 A 的 `local_load`。两个矩阵的来源、dot 的参数角色和计算内容都保持。

### 2.2 规则怎样筛选可移动的操作

Pass 遍历 `LocalLoadOp`，检查目标编码是 `DotOperandEncodingAttr`，并取出 `opIdx`。其中 `opIdx=1` 表示 B。接下来的筛选是：

```cpp
if (opIdx != 1)
  return;
if (!op->hasOneUse())
  return;
auto dotUser = dyn_cast<triton::DotOp>(*op->user_begin());
if (!dotUser)
  return;
auto AOp =
    dotUser.getOperand(0).getDefiningOp<triton::gpu::LocalLoadOp>();
if (!AOp)
  return;
```

这条规则处理 B 只有一个 use、使用者是 dot、A 也由 local_load 产生的形态。它随后确认 B 的定义支配 A 的读取，检查越过的操作，再执行移动：

```cpp
if (!dom.dominates(op.getOperation(), AOp.getOperation()))
  return;
if (crossWriteSideEffectingOp(op, AOp))
  return;
moveAfter(op, AOp);
```

`crossWriteSideEffectingOp` 从 B 后面的操作走到 A，在中间操作的效果中检查需要阻止移动的写效果。这个检查按效果类别处理，没有在此证明两个写入地址互不相交。

两个反例让这些条件具体化：

| 改变 | 实际结果 | 阻止移动的条件 |
|---|---|---|
| B 同时供给两个 dot | B 保留原位置 | `hasOneUse()` 为假 |
| A/B 读取之间插入 `ttng.arrive_barrier` | B 保留原位置 | 跨越的操作带写效果 |

对应输入与前后产物分别是 [多 use](../../../../../examples/triton/results/register_pressure/reorder/convert_cannot_sink/after.mlir)和[写效果](../../../../../examples/triton/results/register_pressure/reorder/sink_convert_idx_1_negative/after.mlir)。屏障例子验证的是 Pass 的顺序判断，独立于后文在 Ada 上执行的 GEMM。

## 3. 下沉到循环：用重复准备换取短区间

同一个 Pass 还尝试将某些片段准备操作放到循环体内。候选是 local_load，或目标为 dot operand 编码的 `convert_layout`；前者把 shared 数据读成局部值，后者为矩阵使用重新组织值。

### 3.1 真实改写

[输入 `sink_fragment.mlir`](../../../../../examples/triton/register_pressure/inputs/sink_fragment.mlir)在循环外准备 A 片段，每轮执行一次矩阵乘累加。最初的转换是：

```mlir
%0 = ttg.convert_layout %arg0 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
```

`%0` 随后被循环里的 dot 使用，因此它要跨循环存活。Pass 将其移动到 dot 前；[实际输出](../../../../../examples/triton/results/register_pressure/reorder/sink_fragment/after.mlir)为：

```mlir
%0 = scf.for %arg3 = %c0_i32 to %arg2 step %c1_i32 iter_args(%arg4 = %cst) -> (tensor<32x32xf32, #mma>)  : i32 {
  %1 = ttg.convert_layout %arg0 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
  %2 = tt.dot %1, %arg1, %arg4 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
  scf.yield %2 : tensor<32x32xf32, #mma>
}
```

A 的 dot 片段现在每轮重新产生，紧接着就被使用；原始 `%arg0` 仍需供后续迭代使用。这一取舍改变了**长期保留的表示与重复转换的次数**。是否减少最终寄存器、是否值得增加转换，要继续看目标分配和执行结果。

### 3.2 一次 use 与循环层次

筛选代码依次检查候选种类、use 数量和所属循环：

```cpp
if (!willIncreaseRegisterPressure(op))
  return;
auto user_begin = op->user_begin();
auto user_end = op->user_end();
if (std::distance(user_begin, user_end) != 1)
  return;
if (user_begin->getParentOfType<scf::ForOp>() ==
    op->getParentOfType<scf::ForOp>())
  return;
opToMove.insert({op, *user_begin});
```

候选收集完成后，Pass 调用 `moveBefore` 把准备操作放到使用者前。若函数还把 A 片段作为另一个结果返回，便会多一次 use；[shared_fragment 对照](../../../../../examples/triton/results/register_pressure/reorder/shared_fragment/after.mlir)中转换因此留在循环外。

这里与 LICM 的方向正好相反。LICM 倾向于把不变量移出循环，减少重复执行；这条规则针对矩阵片段的活跃范围，允许把准备工作放回来。编译器在不同阶段处理不同成本，最后需要检查它们共同形成的代码。

### 3.3 同一 Pass 的其他位置调整

另外几项规则也沿着局部值和 shared 对象的寿命安排位置：

- **转换跨过 dealloc。** 在转换的第一个使用之前，将其移到后面的 local_dealloc 之后。跨线程转换可能需要 shared scratch，这样更早结束的分配有机会供 scratch 复用。
- **尽早初始化 shared。** 对 `local_alloc(src)`，将它移到 src 的定义之后，使源值尽早写入 shared；常量和 splat 来源被跳过，避免为便宜来源提前占用 shared。
- **转置跟随来源。** 将实现 `TransposeOpInterface` 的操作放到来源定义之后，使表示整理靠近产生位置。

[dealloc 对照](../../../../../examples/triton/results/register_pressure/reorder/sink_convert_dealloc/after.mlir)实际出现了第一种移动；[splat 对照](../../../../../examples/triton/results/register_pressure/reorder/no_move_alloc_for_scalar_src/after.mlir)则保留了 alloc 的原位置。各条规则使用自己的筛选条件，最终物理资源由后续分配决定。

## 4. 从寄存器上限到真实 spill

### 4.1 固定矩阵算法，只改变 maxnreg

[实验 `observe.py`](../../../../../examples/triton/register_pressure/observe.py)沿用前面流水章节的 K 分块计算，将输出块设为 `BM=64、BN=128`，每轮 `BK=32`。核心计算为：

```python
acc = tl.full((BM, BN), 0, tl.float32)
for t in range(tiles_count):
    k = t * 32 + r
    av = tl.load(a + i[:, None] * 256 + k[None, :])
    bv = tl.load(b + k[:, None] * BN + j[None, :])
    acc = tl.dot(av, bv, acc)
tl.store(c + i[:, None] * BN + j[None, :], acc)
```

A 的物理大小为 `64×256`，B 为 `256×128`；逻辑 K 之后填零，`tiles_count=ceil(K/32)`。三个版本都使用 4 warp、3 阶段，指针具有 16 字节对齐事实。区别仅为默认分配、`maxnreg=64`、`maxnreg=32`。

`maxnreg` 沿 CUDA 后端的配置进入 IR，最终形成 PTX 的寄存器上限。64 版本包含：

```ptx
.reqntid 128
.maxnreg 64
```

三个版本的 PTX 去掉这条 `.maxnreg` 后逐字相同，因此能把差异追到 ptxas 对同一指令程序的目标分配。[PTX 对该指令的定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#performance-tuning-directives-maxnreg)给出每线程使用寄存器的上限。

### 4.2 资源与机器码对照

Triton 3.8.0、sm_89、RTX 4060 Laptop 上的[实际报告](../../../../../examples/triton/results/register_pressure/report.json)如下。local 空间按每线程字节计，`LDL/STL` 按机器码中静态指令条目计：

| 配置 | 寄存器/线程 | local 字节/线程 | 静态 LDL / STL | shared 字节/CTA | 最大 CTA/SM |
|---|---:|---:|---:|---:|---:|
| 默认 | 161 | 0 | 0 / 0 | 24576 | 3 |
| maxnreg=64 | 64 | 672 | 201 / 219 | 24576 | 4 |
| maxnreg=32 | 32 | 1064 | 363 / 402 | 24576 | 4 |

64 版本的[SASS](../../../../../examples/triton/results/register_pressure/maxnreg64/kernel.sass.txt)中，能找到把值写入栈偏移 `0xd0` 的指令：

```text
STL [R1+0xd0], R37 ;
```

后面又从这个位置读回：

```text
LDL R32, [R1+0xd0] ;
```

写入寄存器为 R37，恢复时使用 R32；局部栈位置跨越了两者之间的执行区间。保存到 local memory 的值通过设备存储层次访问，可能命中缓存，也可能需要访问更远的存储。[CUDA：Local Memory](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#local-memory)

这三个版本的 PTX 都没有 `ld.local/st.local`，local 访问是在 ptxas 分配后出现的。观察最终 cubin 的 SASS，才能看到这次 spill 增加的指令。静态条数描述代码规模；循环执行多少轮、哪些路径实际运行，决定动态访问次数。

### 4.3 正确读取 n_spills 和资源工具

Triton 的 [CUDA `loadBinary`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L296)查询 cubin 中函数的实际属性：

```cpp
CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
    cuFuncGetAttribute(&n_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fun));
CUDA_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
    cuFuncGetAttribute(&n_spills, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun));
n_spills /= 4;
```

因此此版本的 `kernel.n_spills=168` 对应每线程 `168×4=672` 字节 local 空间。它没有统计执行了多少次溢出，也没有逐个标记哪些 SSA 值被溢出。脚本将它还原为字节，并同时保存 `cuobjdump --dump-resource-usage` 和 SASS。

64 版本的[资源文本](../../../../../examples/triton/results/register_pressure/maxnreg64/resources.txt)显示 `REG:64 STACK:672`。其中 `SHARED:0` 描述 cubin 的静态 shared；Triton 启动时申请的 24576 字节是动态 shared，取自 `kernel.metadata.shared`。计算驻留量时需要将它传给驱动。

## 5. 驻留量与性能之间的取舍

### 5.1 多个 CTA 竞争同一 SM 的资源

设备查询得到每 SM 有 65536 个 32 位寄存器、102400 字节 shared、最多 1536 个线程。一个 CTA 有 128 个线程。先忽略寄存器分配粒度，默认版本仅按寄存器估计：

```text
floor(65536 / (161 × 128)) = 3
```

将每线程寄存器压到 64 后，寄存器这一项允许更多 CTA，但 shared 给出的上限为：

```text
floor(102400 / 24576) = 4
```

脚本用真实 cubin 句柄、128 线程和 24576 字节动态 shared 调用[驱动 occupancy API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html)，得到表中的 3、4、4。这个计算纳入目标分配限制；上面的除法用于解释哪项资源起主要作用。

每 CTA 有 4 warp，三个版本最多分别驻留 12、16、16 warp。相对设备最多 48 warp，资源所允许的占用率为 25%、33.3%、33.3%。这是驻留上限；本实验用单 CTA 检查数值，实际运行并没有把整卡工作队列填满。

### 5.2 更多驻留与更多访存同时发生

怎样判断是否需要更多驻留 warp？可以先区分下面三种执行状态：

- **少量 warp 已能供满目标执行单元或内存带宽。** 此时增加驻留量的收益通常有限，较大的 tile 和更好的复用反而可能更有价值。
- **多数 warp 同时等待长延迟依赖，发射端经常缺少就绪工作。** 更多独立 warp 或更多独立指令链都有机会填补空隙，要比较哪一种代价更小。
- **工作总量太少，或所有 warp 被同一屏障/串行链限制。** 单纯增加资源允许的 occupancy，未必能产生新的可执行工作；还要调整任务数量或依赖组织。

这三种状态可以用生成的依赖链、足够大的 grid、执行时间及 profiler 的就绪/等待信息共同区分。下面的资源实验先回答“限制由哪种资源造成”，再把性能判断交给对应工作负载。

降低上限能给其他 CTA 腾出寄存器，但本例同时增加了保存和恢复局部值的指令。到了 32 寄存器版本，shared 已经限制 CTA 数，继续减少寄存器并没有再增加可驻留工作量。

反方向也存在代价。若把 local_load 提前，可能给访存更多提前执行的时间，同时让片段存活更久。软件流水、片段准备位置和寄存器上限因此需要一起看：

1. 从 IR 找到长期保存的是累加器、输入片段还是地址状态。
2. 改变相应配置或局部准备位置，保持计算语义。
3. 核对最终寄存器、shared、local 空间及机器指令。
4. 在足够多 program 的同一工作负载上测量，判断新增并行机会是否抵过额外成本。

本组 60 个 GPU 输入覆盖 K=0、短循环、分块边界和 K=256；FP64 参考及输出保护区检查通过。它建立的是正确性和资源对照，性能比较留在有完整 grid 的 [GEMM 贯通](../cases/gemm.md)中完成。

### 5.3 从驻留容量追到就绪指令

把计算扩为 `1024×512` 乘 `512×1024`，每个 CTA 计算 `64×128` 输出，就有 128 个 CTA 可供全卡执行。这个固定形状的默认 kernel 最终使用 158 个寄存器/线程；限制为 64 后，local 空间变为 688 B。沿同一 PTX 到 ptxas 的对照，再接设备计数，得到：

| 观察 | 默认分配 | `maxnreg=64` |
|---|---:|---:|
| 驱动允许的 occupancy | 25% | 33.33% |
| 实际活跃 warp 占容量比例 | 21.47% | 27.84–27.99% |
| 每调度器每活跃周期的就绪 warp | 0.16 | 0.08 |
| 整次调用的 local 读写 sector 对应字节 | 0 | 388.5 MiB |

资源腾出来后，确实有更多 warp 同时驻留；但执行这些 warp 又增加了 local 保存与恢复，下一条指令更经常等不到输入。驻留提高与就绪减少可以同时发生。对这个输入，四次独立计时中，限 64 版都慢约 6.9–8.0 倍。

由此可以区分两类降低寄存器占用的方法：在 TTGIR 中缩短片段活跃区间，会改变哪些值必须同时保存；在相同 PTX 上硬性限制寄存器，则把重新安排保存位置的工作交给 ptxas。两者都可能减小最终占用，代价要从各自产生的指令和依赖检查。[完整源码判断、SASS、八次计数与计时](../cases/gemm.md#_6-寄存器、驻留与等待怎样共同影响速度)保留在 GEMM 一章，硬件的[驻留与就绪机制](../../../hardware/gpu/microarch/warp_issue.md)解释调度器如何使用这些 warp。

## 6. 实验与练习

从工作区根目录运行，环境与完整产物说明见[实验 README](../../../../../examples/triton/register_pressure/README.md)：

```bash
python blog/examples/triton/register_pressure/observe_reorder.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt
python blog/examples/triton/register_pressure/observe.py --check
```

第一条生成八组 Pass 前后 IR，第二条编译三个资源配置并检查 GPU 结果。要保留修改后的对照，使用 `--out` 指向 `blog/examples/triton/register_pressure/runs/` 下的新目录。

1. 在 `shared_fragment.mlir` 中去掉返回 A 片段的第二个结果，同时修改函数结果类型和 `tt.return`。预测转换的位置，再用 `observe_reorder.py --cases shared_fragment` 核对。
2. 保持主例形状，使用 `observe.py --limits 96 --check`。先预测 shared 限制是否改变；随后比较寄存器、local 空间和最大 CTA 数。
3. 使用 `observe.py --bn 64 --limits 0 --check`。计算新的累加器份额，再核对实际寄存器与 shared。解释这两种资源为什么会同时变化。

## 7. 适用边界

- 原生重排实验验证指定局部规则；GEMM 资源实验保持完整后端流水，两组证据分别回答指令位置与最终分配的问题。
- `ReorderInstructions` 的效果检查需要按实际实现阅读。当前 `hasWriteSideEffect` 在 `getEffectsRecursively` 返回未知时返回 false，尽管其上方注释提到 unknown。扩展到新操作时，应同时检查效果接口和移动规则。
- 寄存器、spill 和驻留量依赖具体工具链与目标，参考报告保存了实际 ptxas 版本。这里没有给三个配置作性能排名。
