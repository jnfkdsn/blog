---
order: 20
title: 数据搬运与多缓冲协议
---

# 数据搬运与多缓冲协议

GPU 计算一块矩阵时，下一块输入还在显存中。如果每次都等计算结束再开始搬运，执行时间里就会反复出现等待。软件流水把未来的搬运提前，多缓冲则为这些提前到达的数据保留空间。

**一个缓冲槽对应一块正在周转的数据。** 搬运者向槽中写入，消费者等待数据就绪后读取，所有旧读取完成后，槽才可以交给下一块。编译器要共同安排槽数、地址、读取时机和覆盖时机。本篇先追踪这些空间与生命周期的决定；后面的[流水调度](../scheduling/pipeline_schedule.md)与[流水展开](../scheduling/pipeline_expansion.md)再解释跨迭代执行顺序。

## 1. 两条依赖与槽的生命周期

### 1.1 一块数据从取得槽位到释放槽位

对同一块输入，首先存在“写完成 → 读取”的依赖。对复用同一个槽的两块输入，还存在“旧读取完成 → 新写入”的依赖。增加槽位能够让不同块分别占据空间，从而允许一块被消费时，另一块正在搬入。

用 `P(t)` 表示开始向槽写第 t 块，`R(t)` 表示这块数据的最后一次槽内访问已经完成。N 个槽按 `slot(t)=t mod N` 轮换，安全复用要求：

```text
R(t) 必须先于 P(t+N)
```

这里的先后包含所有需要协作的线程或异步引擎。另一个约束是写入完成先于首次读取。两者共同描述每块数据的占用区间；任意时刻同时占用的区间数，给出所需槽数的下界。

这也是多缓冲与空间分配的连接：分配器接收已经确定的槽形状，调度与缓冲构造负责决定多少轮数据必须共存。若提前程度增加，共存轮数会增加；若更早完成最后一次读取，就可能提早释放槽位。

### 1.2 阶段距离与同一轮内的先后

设生产到消费相隔 D 个推进步，D>0；每步准备一块，稳态第 k 步同时消费块 k、生产块 k+D。若同一步先完成旧消费再开始新生产，N=D 就可以复用；若先生产后消费，至少需要 D+1 个槽：

```text
先完成旧消费，再生产：N ≥ D
先生产，再完成旧消费：N ≥ D+1
```

这个公式对应规则轮转且消费完成点已知的模型。若矩阵引擎在发出操作后仍从 shared 取数，应把完成点延长到匹配的等待；若有多个消费者，取最后完成的那个。遇到不同速率或不规则消费，应直接比较占用区间，不能只看一个 `num_stages` 数字。

### 1.3 Shared 数据与寄存器片段的寿命

以每次搬运一个 `32×32` FP16 tile 为例，单槽占 2048 字节。两槽时，块 0 和块 1 可以分别占用 slot 0、slot 1；块 2 再使用 slot 0。复用的前提是块 0 对该槽的读取已经结束。

在 sm_89 的 `mma.sync` 路径上，矩阵片段先由 shared 读进寄存器，再送给 MMA。槽的占用期可以在最后一次 shared 读取完成后结束，寄存器中的片段还可以继续参与计算。因此需要区分两个寿命：**shared 中这份输入的寿命，以及读出来的寄存器值的寿命。**

![两组输入的多缓冲地址与生命周期](../images/multibuffer-addresses.svg)

图中 A、B 有各自的分配区，每区两个槽。底部回到搬运者的箭头表示旧 shared 读取完成后允许覆盖；MMA 使用寄存器片段继续计算。读取完成还要满足参与线程之间的协作条件，后面会在真实 PTX 中看到相应屏障。

## 2. 一个真正形成流水的矩阵循环

[配套程序](../../../../../examples/triton/software_pipeline/observe.py)计算一个 `32×32` 输出块，每轮沿 K 处理 32 个元素。A 的物理形状是 `32×256`，B 是 `256×32`；输入基地址满足 16 字节对齐。参数 `tiles_count` 决定本次使用前几个 K 块，范围为 0 到 8。

下面是程序的循环。`i`、`j`、`r` 都由 `tl.arange(0,32)` 产生：

```python
acc=tl.full((32,BN),0,tl.float32)
for t in range(tiles_count):
    k=t*32+r
    av=tl.load(a+i[:,None]*256+k[None,:])
    bv=tl.load(b+k[:,None]*BN+j[None,:])
    acc=tl.dot(av,bv,acc)
tl.store(c+i[:,None]*BN+j[None,:],acc)
```

每轮的 A、B 输入分别是一个 `32×32` FP16 tile，累加器为 FP32。为了单独观察循环搬运，实验预先把逻辑 K 之外的输入补成零。例如 K=65 时，循环执行三轮，最后一轮的 31 个补零元素都位于已分配的存储中。

同一程序用 `num_stages=1、2、3、4` 编译，实际结果如下：

| 配置 | 每个输入的异步轮转槽 | 完整 kernel 的 shared 用量 | PTX 搬运路径 |
|---|---:|---:|---|
| 1 | 无异步轮转槽 | 4096 B | global load 与 shared 暂存 |
| 2 | 1 | 4096 B | `cp.async` |
| 3 | 2 | 8192 B | `cp.async` |
| 4 | 3 | 12288 B | `cp.async` |

第一行的 shared 用于矩阵输入准备和布局转换。后三行的槽数由生产与消费的相对阶段决定，下面以三阶段配置追踪这个决定。

## 3. 调度距离怎样变成缓冲槽数

### 3.1 stage 与 cluster 提供两种顺序

调度后的 IR 给操作附上 `loop.stage` 与 `loop.cluster`。stage 表示同一原始迭代中，操作处于哪个相对流水阶段；cluster 给展开后的操作提供先后次序。本例 A、B 的 load 位于 stage 0、cluster 2，使用输入的布局转换与 dot 位于 stage 2、cluster 0。

这组安排让输入提前两轮准备，并让稳态循环先读取旧槽，再向可复用的槽发出未来搬运。数据从 stage 0 保留到 stage 2，因此每个输入需要两个轮转槽。

[LowerLoops.cpp 的 `getDefUseStageDiff`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/LowerLoops.cpp#L76)取得定义和使用者的调度位置，计算保留距离。随后 `lowerLoads` 把距离交给分配函数：

```cpp
for (auto &[loadOp, asyncLoad] : asyncLoads) {
  Value alloc = createAlloc(forOp, loadOp, asyncLoad.sharedEncoding,
                            asyncLoad.stageDiff);
  asyncLoad.alloc = alloc;
  loadGroups.insert({asyncLoad.stageDiff, {}});
  if (isTMALoad(loadOp)) {
    loadGroups[asyncLoad.stageDiff].hasTMALoad = true;
  }
}
```

相同槽数的 load 可以共用轮转计数器，A 与 B 仍分别分配存储。`createAlloc` 在原 tensor 形状前加上距离这一维：

```cpp
SmallVector<int64_t> bufferShape(ty.getShape().begin(), ty.getShape().end());
bufferShape.insert(bufferShape.begin(), distance);
Type memdescType = ttg::MemDescType::get(bufferShape, ty.getElementType(),
                                         sharedEnc, sharedMemorySpace,
                                         /*mutableMemory=*/true);
Value alloc = ttg::LocalAllocOp::create(builder, loc, memdescType);
```

于是[缓冲构造后的真实 IR](../../../../../examples/triton/results/software_pipeline/stages3/buffered.mlir)出现两个分配：

```mlir
%10 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
%11 = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
```

这里最前面的 2 是槽位数。每个槽内部继续使用 `#shared` 指定的 swizzle；原有 tile 的二维坐标关系保留。

### 3.2 为什么还要看同一轮里的先后顺序

假设提前距离仍为两轮，但消费操作排在未来复制之后。准备块 t+2 时，`(t+2)%2 == t%2`，新复制会覆盖块 t 尚未读取的槽。这种顺序下，两槽不足。

源码在使用者 cluster 晚于定义 cluster 时，给计算的使用阶段多加一轮：

```cpp
if (*_useCluster > *defCluster) {
  // Check if we need extra buffer due to unusual execution order
  // The issue occurs when users of the load are scheduled in a later
  // cluster, which happens when conditional code gets moved to epilogue
  // cluster. This creates a race condition where the local load happens
  // after the global-to-local copy for the next pipeline stage starts.
  _useStage++;
}
```

[受控变体](../../../../../examples/triton/results/software_pipeline/later_cluster/scheduled.mlir)保持 stage 0→2，只把消费 cluster 从 0 改为 3，复制仍在 cluster 2。重新运行缓冲构造，A、B 的类型均变为 `3x32x32xf16`。新增槽将这次未来写与尚未结束的旧读分开。这个变体只检查原生 IR 构造与 verifier，未执行修改后调度的 GPU kernel。

主例对应 `D=2、先消费`，变体对应 `D=2、先生产`，正好落到第 1 节的两种情况。实现还会区分普通读取与需要保留存储的异步等待：普通读取可以先搬出片段、由新 SSA 值服务后续计算；关联的 `WaitBarrierOp` 则可能要求延长槽位寿命。`getDefUseStageDiff` 专门把最远等待纳入计算，不能把所有使用都当作发射当下便结束的普通 load。

因此，槽数来自数据存活区间和操作顺序。相同 `num_stages` 可以因为消费者位置不同而需要不同空间；异步矩阵消费者还要把它的完成等待纳入生命周期。

## 4. 写入索引与读取索引怎样进入 IR

### 4.1 两个计数器

缓冲构造为循环增加 `insertIdx` 和 `extractIdx`，都从 -1 开始，每次先加 1，到达槽数时归零。源码的 [`createIncrementModulo`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/PipeliningUtility.cpp#L580)生成比较和 select：

```cpp
Value addOne = arith::AddIOp::create(builder, loc, counter, one);
Value outOfRangeCond = arith::CmpIOp::create(
    builder, loc, arith::CmpIPredicate::sge, addOne, modulus);
if (outWrapCond)
  *outWrapCond = outOfRangeCond;
return arith::SelectOp::create(builder, loc, outOfRangeCond, zero, addOne);
```

两槽时，计数依次为 `0、1、0、1…`。写计数器的更新位于生产阶段，读计数器的更新位于消费阶段。后续展开将二者移到不同的迭代位置，因此当前消费者可以读取块 t，生产者同时准备块 t+2。

分开维护两个计数器，也使展开器能够在各自阶段重建索引，减少跨多轮携带一个索引值的需要。

### 4.2 一个 load 变为搬运、提交、等待与读取

`createAsyncCopy` 用写入索引建立目的槽视图，发出复制和 commit，再在消费者的阶段建立 wait 与读取。下面是 A 的原生改写片段：

```mlir
%39 = ttg.memdesc_index %10[%27] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
%40 = ttg.async_copy_global_to_local %38, %39 {contiguity = 8 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
%41 = ttg.async_commit_group tokens %40 {loop.cluster = 2 : i32, loop.stage = 0 : i32}
%42 = ttg.async_wait %41 {loop.cluster = 0 : i32, loop.stage = 2 : i32, num = 0 : i32}
%43 = ttg.memdesc_index %10[%30] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
%44 = ttg.local_load %43 token %42 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
```

六条操作分别承担以下工作：

| 值 | 含义 |
|---|---|
| `%39` | 用写索引 `%27` 选出的槽，仍引用 `%10` 的存储 |
| `%40` | 将 `%38` 的 global 数据异步写入该槽，并产生 token |
| `%41` | 提交复制组，提供等待目标 |
| `%42` | 等待该组达到消费者需要的完成条件 |
| `%43` | 用读索引 `%30` 选出的槽 |
| `%44` | 读取已就绪的 shared 数据，交给布局转换与 dot |

`ttg.memdesc_index` 缩去最前面的槽维，产生一个共享存储视图。两个视图可以在不同时间选择同一槽，并没有重新申请一块内存。

这个阶段保留单个原始迭代的结构，stage/cluster 描述待展开的顺序。紧接着的流水展开才把未来复制移到起步与循环中相应位置，接上跨轮 token，并调整 wait 的组数。

## 5. 等待复制与允许覆盖

### 5.1 commit group 的计数单位

起步阶段为 A0、B0、A1、B1 各提交一组复制。准备读取 A0/B0 时，需要前两组完成；A1/B1 可以继续在途。完整 [PTX](../../../../../examples/triton/results/software_pipeline/stages3/kernel.ptx)因此出现：

```ptx
cp.async.wait_group 	2;
bar.sync 	0;
```

`wait_group 2` 允许最近的两个已提交组仍未完成。这里 A、B 各提交一组，所以数值 2 对应一轮未来输入。其单位是 **commit group**，不是两个缓冲槽，也不是两个 tile。[PTX 的等待语义](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all)按提交顺序规定这一条件。

每个线程的 wait 确认自己的复制完成；相邻的 CTA 屏障让协作搬运的线程到达共同的读取边界。随后 `ldmatrix` 读取矩阵片段。最终 kernel 还有预取与片段拆分，具体指令顺序可以比缓冲构造时的 IR 更细。

### 5.2 覆盖前保护旧读取

本例稳态中，shared 的旧片段读进寄存器后，后续 `cp.async` 才能安全复用该槽。PTX 在新复制前另有 `bar.sync 0`，确保相关线程完成旧读取。这个屏障保护的是槽的另一端：**读完再写**。

两端缺一项会产生不同错误：

- 缺少复制完成条件：消费者可能读到尚未搬入的新值。
- 缺少旧读取完成条件：较快线程的新复制可能覆盖其他线程仍在读取的数据。

循环退出后还有 `cp.async.wait_group 0`，排空剩余复制，再允许这片 shared 存储用于后续工作。具体屏障来自共享存储依赖分析，[同步章节](../analysis/synchronization.md)已解释其 RAW/WAR/WAW 判断。

### 5.3 跟踪五轮槽位

三阶段配置中，起步提交块 0、1。下表描述展开后的槽位生命周期，`A/B[t]` 表示第 t 个 K 块的两份输入：

| 消费轮 t | 先读取的槽 | 旧读完成后可写入 | 另一槽保存的内容 |
|---:|---|---|---|
| 0 | slot 0：A/B[0] | slot 0 ← A/B[2] | A/B[1] |
| 1 | slot 1：A/B[1] | slot 1 ← A/B[3] | A/B[2] |
| 2 | slot 0：A/B[2] | slot 0 ← A/B[4] | A/B[3] |
| 3 | slot 1：A/B[3] | 后续有效输入已结束 | A/B[4] |
| 4 | slot 0：A/B[4] | 后续有效输入已结束 | 无后续消费者 |

最后两轮的未来复制位置仍可出现在代码中，但执行谓词关闭其有效 global 读取。mask 为假的复制和 commit 也参与实际队列协议，所以 wait 值需要依据生成的提交顺序计算。起步和尾部谓词在[流水展开](../scheduling/pipeline_expansion.md)中继续追踪。

## 6. 空间成本与异步搬运的入口条件

### 6.1 输入槽与后处理暂存的复用

两个输入各有两个槽，总输入空间为：

```text
2 个输入 × 2 个槽 × 32 × 32 × 2 字节 = 8192 字节
```

[实际分配 IR](../../../../../examples/triton/results/software_pipeline/stages3/allocated.mlir)给 A 的起始偏移为 0，B 为 4096。A 的两槽位于 0、2048，B 的两槽位于 4096、6144，正好对应开头的图。

矩阵结果留在寄存器累加器中。写回前的布局转换需要 shared scratch，但此时输入循环已经结束，分配器让它复用偏移 0。因此最终需求是 8192 B，按所有临时对象大小直接相加会高估这一例的同时存活空间。

增加到四阶段后，每份输入需要三个槽，输入空间上升到 12288 B。更多槽增加可提前的数据数量，也占用更多片上容量。实际速度还受搬运吞吐、计算长度和并发限制，这里先核对结构与数值。

还可以沿另一个方向调整：在已经满足到达延迟的前提下减少槽数，可能让一个 SM 同时容纳更多 CTA。若因此重新暴露等待，则得不偿失。比较候选时应同时看“每 CTA 的重叠机会”和“整 SM 能并行推进多少工作”；双缓冲和三缓冲只是这项选择的不同结果。

### 6.2 对齐事实决定能否使用 cp.async

将编译输入的基指针对齐属性从 16 改为 1，保持同一程序、三阶段配置与数值输入，实际结果变为：没有异步复制槽，shared 为 4096 B，PTX 中没有 `cp.async`。这份[对照结果](../../../../../examples/triton/results/software_pipeline/no_alignment/stages3/latency.mlir)中，load 没有取得流水 latency 标记。

原因在候选筛选。[`canBeConvertedToAsyncLoad`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/PipeliningUtility.cpp#L295)结合连续性和 mask 估计一次可搬运的宽度：

```cpp
unsigned vec = axisInfoAnalysis.getContiguity(ptr);
if (auto mask = loadOp.getMask())
  vec = std::min<unsigned>(vec, axisInfoAnalysis.getMaskAlignment(mask));
```

随后将元素数乘以元素位宽，要求至少 32 bit，即 4 字节。失去对齐保证后，这组 FP16 读取只得到一个元素的安全宽度，即 2 字节，未通过候选筛选。LowerLoops 还会检查 shared 布局支持的复制宽度。前面 [AxisInfo](../analysis/axis_info.md)与 [Coalesce](../analysis/coalescing.md)取得的信息，由此影响到流水能否形成。

## 7. 观察与练习

[实验入口](../../../../../examples/triton/software_pipeline/README.md)提供统一命令。`scheduled.mlir` 是阶段安排，`buffered.mlir` 是缓冲构造，`expanded.mlir` 是流水展开；`ttgir.mlir` 与 `kernel.ptx` 来自完整后端。三个相邻章节使用这套产物继续追踪。

1. 选择二阶段与四阶段结果，核对 `memdesc` 最前一维、shared 用量和 `wait_group` 数值。按 A、B 每轮各提交一组解释这三个数分别从哪里来。
2. 保持三阶段，将 BN 改为 64。先计算 A、B 各自的槽大小与输入总空间，再运行 `--stages 3 --bn 64`，对照分配偏移与数值检查。
3. 推演题：两槽仍提前两轮，若新复制排在旧读取之前，指出第一处槽位冲突。对照 `later_cluster` 的前后 IR，说明增加一个槽怎样解除这次重叠。

## 验证范围

源码固定为 Triton 3.8.0、提交 `c01b6774b1865984607d89d89d3a10833de92037`，目标为 sm_89。四种深度、无对齐保证变体与 BN=64 练习共核对 120 组 GPU 矩阵结果，包含零次、单轮、短循环及补零尾块；输入采用可精确累加的小整数，输出与 FP64 参考一致，尾部哨兵保持。cluster 变体仅有原生 IR 构造验证。本篇没有性能测量。

本篇解释输入的 global→shared→寄存器路径。直接从 shared 异步消费矩阵的架构，还要把对应矩阵指令的完成等待接入槽生命周期；后续现代架构章节分别展开。
