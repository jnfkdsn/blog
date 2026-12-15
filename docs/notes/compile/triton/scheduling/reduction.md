---
order: 10
title: 并行归约的分层实现
---

# 并行归约的分层实现

归约将一个轴上的多个值合成一个结果。计算已经分布到线程以后，编译器要判断：哪些值属于同一个结果，它们现在由谁持有，以及怎样把它们送到一起。

Triton 按协作范围逐层完成这件事：**线程内合并 → warp 内合并 → 必要时跨 warp 搬运部分和，再做一次 warp 内合并。** 布局决定每层还有多少独立输入，合并 region 决定收到两个值后做什么。局部加法、shuffle 和 shared 通信因此能共同实现同一个 `tt.reduce`。

这一过程也包含明确的优化选择：先压缩本线程的数据，缩小通信量；只交换归约轴涉及的 lane 位，保留其他输出的独立性；在类型和参与范围合适时使用目标专用归约指令。浮点配对改变时的误差见[浮点归约与可重复性](../semantics/reduction_numerics.md)。

## 1. 从归约语义到线程分工

### 1.1 输入轴、合并函数与结果布局

对一个 `4×32` 的块 `A` 沿列求和：

```text
s[i] = Σ A[i,j],  j=0…31，i=0,1,2,3
```

输出有四个元素，每个元素对应一行。配套[完整 kernel](../../../../../examples/triton/reduction/observe.py)先按二维索引加载 `A`，然后执行 `gl.sum(v,1)`。生成的 [TTGIR](../../../../../examples/triton/results/reduction/rows_split/input.mlir)中，归约部分是：

```mlir
%18 = "tt.reduce"(%17) <{axis = 1 : i32}> ({
^bb0(%arg4: f32, %arg5: f32):
  %23 = arith.addf %arg4, %arg5 : f32
  tt.reduce.return %23 : f32
}) : (tensor<4x32xf32, #blocked>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
```

`axis=1` 指定被消去的列维。region 接收两份局部结果，执行加法，再交回合并后的结果。输出的 Slice 布局从输入布局中去掉列维，保留行的分布关系；不同线程可能因此持有同一个输出的副本。

求最大值时，合并体换成最大值操作。需要同时维护值与索引的 argmax，则让 region 同时接收和返回这两个分量。lowering 负责传送这些分量，再应用原 region；具体计算随 region 改变，通信范围仍由归约轴和布局决定。

### 1.2 同一行可以在一个 warp，也可以分散在四个 warp

实验固定形状 `4×32`、四个 warp，先比较两种布局：

```mlir
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#split = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
```

这两行是用于比较的属性命名；完整产物各自将输入布局打印为 `#blocked`。

| 布局 | `warp=w, lane=l` 持有的元素 | 一行分布在哪里 |
|---|---|---|
| `#rows` | `A[w,l]` | 一个 warp 的 32 个 lane |
| `#split` | `A[l//8, 8*w+l%8]` | 四个 warp，每个 warp 持有 8 列 |

两者都恰好覆盖 128 个输入。第一种中四个 warp 分别计算四个独立结果；第二种中每个 warp 都要计算四份行的部分和。**是否跨 warp 归约，取决于同一输出的输入是否跨 warp。**

## 2. 线程内归约：先缩减寄存器中的值

每线程持有多份归约输入时，先在寄存器内合并，能减少需要交换的值。源码入口 [ReduceOpConversion::matchAndRewrite](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp#L34)按下面的顺序调用两个阶段：

```cpp
// First reduce all the values along axis within each thread.
std::tie(regLl, accs) =
    reduceWithinThreads(op, std::move(regLl), std::move(accs), rewriter);

// Then reduce across threads within a warp.
std::tie(regLl, accs) =
    reduceWithinWarps(op, std::move(regLl), std::move(accs), rewriter);
```

`accs` 保存各线程持有的 LLVM 值，`regLl` 记录这些值当前的分布。每完成一次合并，二者一起更新：数值数量减少，对应归约坐标的布局基向量也被消去。

例如把 `#split` 的 `sizePerThread` 改成 `[1,4]`，一个 warp 已覆盖完整 `4×32`：

```text
row = lane // 8
col = 4 * (lane % 8) + register_slot
register_slot = 0,1,2,3
```

每个线程先将四列合成一个局部和，再由同行的八个 lane 继续合并。编译结果只需要距离 `4、2、1` 的三轮 shuffle，shared 为 0。其余 warp 持有副本，最终 store 的线程谓词选择有效写出者。

局部合并省下了跨 warp 通信，但每线程同时持有的输入更多，访存分布也随之改变。实际优化需一起考虑加载效率、寄存器占用与活跃线程。单独减少 shuffle 数量，只说明通信结构发生了变化。

## 3. Warp 内归约：由轴选出 lane 位

### 3.1 交换距离来自布局的基向量

`#split` 中 `row=lane//8`、`col=8*warp+lane%8`。lane 低三位改变列，高两位改变行。它的五个 lane 基向量为：

| lane 位 | XOR 距离 | 改变的坐标 `(row,col)` | 沿列归约是否使用 |
|---:|---:|---|---|
| 0 | 1 | `(0,1)` | 使用 |
| 1 | 2 | `(0,2)` | 使用 |
| 2 | 4 | `(0,4)` | 使用 |
| 3 | 8 | `(1,0)` | 保留独立行 |
| 4 | 16 | `(2,0)` | 保留独立行 |

[reduceWithinWarps](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp#L328)逐位检查归约坐标：

```cpp
unsigned reduceLaneIdMask = 0;
for (unsigned bit = 0; bit < laneBases.size(); ++bit) {
  if (laneBases[bit][op.getAxis()] != 0) {
    reduceLaneIdMask |= 1u << bit;
  }
}
```

于是 `axis=1` 得到 `reduceLaneIdMask=0b00111`。这里的 mask 表示**参与交换的 lane 编号位**，和 `tt.load` 的有效元素 mask 是两个不同对象。

保持布局不变，改为 `axis=0` 求列和，参与的位变成 `0b11000`，交换距离为 `16、8`。这时每个 warp 已持有所在八列的全部四行输入，归约直接在 warp 内完成。

### 3.2 每轮交换合并互不重叠的部分

在 `#split` 的一行内，八个 lane 分别持有 `x0..x7`。源码按 lane 位从高到低执行 XOR butterfly：

```cpp
for (int bit = llvm::Log2_32(warpSize) - 1; bit >= 0; --bit) {
  unsigned mask = 1u << bit;
  if ((reduceLaneIdMask & mask) == 0)
    continue;
  SmallVector<Value> shfl(op.getNumOperands());
  for (unsigned i = 0; i < op.getNumOperands(); ++i) {
    shfl[i] = targetInfo.shuffleXor(rewriter, op.getLoc(), acc[i], mask);
  }
  accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl);
}
```

只跟踪 lane 0 的依赖，就能看清合并规模：

```text
初始：x0
距离4：x0 + x4
距离2：(x0+x4) + (x2+x6)
距离1：前四项的和 + (x1+x5+x3+x7)
```

每轮读取伙伴在该轮开始时的局部结果，合并规模从 1、2、4 扩展到 8。同行的八个 lane 最终都得到同一份和，形成副本；高两位始终保持，四行的结果互不混合。

这是一种组内 **all-reduce**：结果保留在参与组的每个 lane。它恰好适合 Slice 布局——去掉归约坐标后，原先只在该坐标上不同的 lane 映到同一个输出。若消费者只需要一个代表线程，可以再由存储谓词选择写出者；若后面还要把结果广播回本行，这些副本已经处于可用位置。

从集合看，每轮把两份互不相交的输入子集合并，最终每个输出副本恰好包含全部归约输入一次。这给出了结构上的正确性检查。合并操作还须允许这种重组；浮点和的不同配对会改变舍入，数值约束由[归约语义](../semantics/reduction_numerics.md)单独说明。

### 3.3 判断如何进入 LLVM 与 PTX

`rows_split` 的[原生 lowering 结果](../../../../../examples/triton/results/reduction/rows_split/lowered.mlir)把第一轮的距离 4 写进了 `nvvm.shfl.sync`：

```mlir
%146 = llvm.mlir.constant(4 : i32) : i32
%147 = llvm.mlir.constant(31 : i32) : i32
%148 = llvm.bitcast %145 : f32 to i32
%149 = llvm.mlir.constant(-1 : i32) : i32
%150 = nvvm.shfl.sync bfly %149, %148, %146, %147 : i32 -> i32
%151 = llvm.bitcast %150 : i32 to f32
%152 = llvm.fadd %145, %151 : f32
```

`%145` 是当前线程的 FP32 值。shuffle 传递 32 位数据，所以先按位看作 `i32`，收到后再按位看回 `f32`；真正的数值运算是最后的 `llvm.fadd`。`%146` 指定 XOR 距离，`%149=-1` 对应参与指令的完整 warp 掩码。后面的两轮使用距离 2、1。

这段 LLVM dialect 最后形成 PTX 的 `shfl.sync.bfly.b32` 与浮点加法。换成列归约，实际 PTX 只出现 `16、8` 两个距离，和基向量判断一致。

## 4. 跨 warp 归约：把部分和重新分到 lane

### 4.1 第一轮之后还缺什么

`#split` 沿列归约完成第一轮后，每个 warp 为每行产生一份 8 列部分和。若输入是按行排列的 `0..127`，第 0 行的四份部分和为：

| warp | 列范围 | 部分和 |
|---:|---|---:|
| 0 | 0..7 | 28 |
| 1 | 8..15 | 92 |
| 2 | 16..23 | 156 |
| 3 | 24..31 | 220 |

最终第 0 行的和为 496。其他三行也各有四份部分和，总共 `4行×4份×4字节=64字节` 独立数据。只需要交换这些部分和，原来的 128 个输入已经合并完毕。

### 4.2 中间布局将 warp 维度转成 lane 维度

第一轮过后，原来沿列变化的三个 lane 基向量成为零：同一行的八个 lane 已持有相同结果。warp 的两个基向量仍改变列，表示四份尚未合并的部分和。

[ReduceOpHelper::getInterLayout](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L327)利用这些空出的 lane 位，把剩余 warp 位交换进去：

```cpp
if (zeroLaneBases.size() >= totalAxisBases) {
  unsigned laneIdx = 0;
  for (unsigned idx : warpAxisBases) {
    std::swap(laneBases[zeroLaneBases[laneIdx]], warpBases[idx]);
    ++laneIdx;
  }
```

上面是该分支中处理 warp 位的完整循环；同分支后面还处理 cluster 的 block 位。当前单 CTA 例子的中间映射是：

```text
第一轮后：
  lane = [(0,0), (0,0), (0,0), (1,0), (2,0)]
  warp = [(0,8), (0,16)]

换到中间布局：
  lane = [(0,8), (0,16), (0,0), (1,0), (2,0)]
  warp = [(0,0), (0,0)]
```

现在，同一行的四份部分和落到同一 warp 的四个 lane 位置，距离 2、1 就能合并。中间布局不是只改类型：这些值原来属于不同 warp，必须通过 shared 真正交换。

一般布局中，空 lane 位未必足够。`getInterLayout` 随后还有两种安排：若全部剩余归约位能放进 lane，就暂时把其他输出坐标换到 warp/block，合并后再恢复结果布局；若连 lane 容量也不足，就先移入一部分 warp 归约位，完成一轮后继续。外层循环反复进行“搬进 lane → 合并”，直到归约轴只剩一个位置。

每轮真正参与合并的归约位被消去，因此尚未合并的独立部分会减少；因搬运移走的其他输出坐标则必须在最后重新接回要求的 Slice 布局。本例的空位充足，所以只展示一次中转。源码中的多轮循环处理更分散的布局，通信成本也随中转和恢复次数增加。

### 4.3 布局转换产生 shared 写、同步与读

`matchAndRewrite` 在归约轴仍有多个位置时取得中间布局，再转换值的分布：

```cpp
while (regLl.getOutDimSize(kAxis) != 1) {
  LinearLayout tmpLl = ReduceOpHelper::getInterLayout(regLl, axis);
```

该循环接着调用 `convertLayoutValues`，再调用 `reduceWithinWarps`。`convertLayoutValues` 创建 `ttg.convert_layout` 并传递已分配的 scratch 偏移，复用[布局转换 lowering](../layouts/conversions.md)完成通信。

[实际 PTX](../../../../../examples/triton/results/reduction/rows_split/kernel.ptx)按以下顺序执行，下面只列操作与数据关系：

```text
shuffle 4、2、1 + add    → 每warp、每行一份部分和
st.shared              → shared[warp * 4 + row]
bar.sync 0             → 等待所有参与线程完成写入
ld.shared              → 按中间布局读取四个warp的部分和
shuffle 2、1 + add      → 得到完整行和
st.global              → 由有效输出线程写出四个结果
```

例如读取者的 `row=lane//8`、`partial_id=lane%4`，读取地址是 `16*partial_id+4*row` 字节。四份来自不同 warp 的值经过这次地址重排，在一个 warp 内相遇。编译元数据报告 shared 为 64 字节，PTX 出现一次 CTA barrier。

若采用 `#rows`，归约之后同一行已经完整，warp 位只区分不同的行。归约轴大小已变成 1，跨 warp 循环直接结束，shared 为 0。

## 5. 目标专用归约指令

上述 shuffle 路径可以应用原有合并 region。目标后端还会尝试更直接的硬件归约。`warpReduce` 先询问后端，成功后就完成这一层：

```cpp
if (targetInfo.warpReduce(rewriter, op.getLoc(), acc, op,
                          reduceLaneIdMask)) {
  return;
}
```

固定版本 [NVIDIA TargetInfo](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/TargetInfo.cpp#L485)先要求完整的 32-lane 归约，再匹配合并操作和目标能力：

```cpp
constexpr unsigned kWarpSize = 32;
unsigned fullMask = kWarpSize - 1;
if (reduceLaneIdMask != fullMask)
  return false;
```

在 `sm_89`，32 位整数加法符合这个路径。将 `#rows` 的输入和输出改成 `i32`，编译产物使用 `redux.sync.add.s32`，替代五轮 shuffle 与相应加法。FP32 求和继续走 shuffle。

保持 `i32`，再把布局改成 `#split`：每次只在八个 lane 的组内合并，`reduceLaneIdMask=7`，没有进入这条专用路径。实际产物恢复为 `4、2、1`，shared 交换后再执行 `2、1`。目标支持一种指令，还需要满足当前编译器的选择条件。

## 6. 对照结果与成本

七个配置使用同一 `4×32` 程序，完整结果见[实验报告](../../../../../examples/triton/results/reduction/report.json)。其中六个配置的核心区别如下：

| 配置 | 合并范围 | shuffle 距离，按执行顺序 | shared | CTA barrier |
|---|---|---|---:|---:|
| `rows_warp` | 一行由一个 warp 持有 | 16,8,4,2,1 | 0 B | 0 |
| `rows_split` | 一行分给四个 warp | 4,2,1 → 2,1 | 64 B | 1 |
| `columns` | 保持 split 布局，改为求列和 | 16,8 | 0 B | 0 |
| `rows_local4` | 每线程四列，同一 warp 覆盖整行 | 4,2,1 | 0 B | 0 |
| `rows_integer` | 完整 warp 的整数行和 | 专用 `redux` | 0 B | 0 |
| `rows_partition_integer` | 整数行和，每 warp 只持八列 | 4,2,1 → 2,1 | 64 B | 1 |

这里的优化围绕真实数据依赖展开：局部合并缩小交换量；布局让同一结果更集中；专用指令缩短 warp 合并序列。代价还包括加载时的地址分布、每线程值数量，以及生产者或消费者要求其他布局时新增的转换。

GPU 检查覆盖完整 `4×32`、尾部 `3×17`、单元素和空维度，每种形状分别使用递增与随机小整数输入，另检查输出保护区。小整数的 FP32 求和可精确比较；浮点误差压力输入保存在前一章。当前数据说明生成结构与数值正确性，性能比较需要固定工作规模后另行测量。

## 7. 练习与真实 C++ 修改

### 7.1 非连续 lane 位

第七个配置 `rows_interleaved` 使用显式 Linear Layout：

```mlir
#linear = #ttg.linear<{register = [], lane = [[0, 1], [1, 0], [0, 2], [2, 0], [0, 4]], warp = [[0, 8], [0, 16]], block = []}>
```

仍沿列求和。先求第一轮的 `reduceLaneIdMask` 与交换距离，再推导中间布局会占用哪些 lane 位。对照[完整输入](../../../../../examples/triton/results/reduction/rows_interleaved/input.mlir)和生成的 [PTX](../../../../../examples/triton/results/reduction/rows_interleaved/kernel.ptx)，检查两轮交换为什么出现不同的距离集合。

复现入口与结果文件说明集中在[实验 README](../../../../../examples/triton/reduction/README.md)。

### 7.2 T3：恢复轴相关的 lane 判断

T3 修改真实 `ReduceOpToLLVM.cpp` 中的 lane 位选择。任务骨架保留整个 lowering，只把上述判断改成“所有 lane 位都参与”。你需要根据归约轴恢复选择，保持其他独立输出的坐标。

[源码修改指南](../guides/local_changes.md#t3-native)提供独立副本与构建命令。检查器将这里的七份 TTGIR 交给你构建的 `triton-opt`，核对真实 LLVM dialect 中的交换距离、shared 大小和专用整数指令。非连续 lane 位的配置用于检查实现是否真的读取了布局，而非只按参与线程数量生成固定距离。

这七组针对单 CTA、`sm_89`。跨 program 的大归约还需要算法层明确分阶段临时区或原子汇总；cluster 归约依赖相应目标硬件与布局，另随现代架构展开。
