---
order: 40
title: 布局转换的通信与成本
---

# 布局转换的通信与成本

在 [Coalesce](../analysis/coalescing.md) 中，编译器为了让访存更连续，给 load 换了一种布局，再用 `ttg.convert_layout` 将读取结果交给后面的计算。[Linear Layout](./linear.md) 解释了怎样根据源、目标布局找到每个元素的来源。接下来要解决的是执行问题：**元素现在由线程 A 持有，后面的操作却要求线程 B 使用它，GPU 怎样把这个值交过去？**

布局转换的实现取决于数据需要移动多远。同一线程持有的几个值可以重新排列；同一 warp 的线程可以用 shuffle 交换值；跨 warp 的值可以通过 shared memory 中转。编译器还要比较交换指令的复杂程度，选择临时存储布局，并安排写入、等待和读取的顺序。

这项工作发生在 TritonGPU 向 LLVM/NVVM 的 lowering 中。上游 Pass 已经确定 `convert_layout` 的两端编码；lowering 将它落实为每个线程执行的指令。下面从“找到来源”开始，沿真实 IR、源码和 PTX 看这几条路径。

## 1. 布局转换的输入与输出

### 1.1 逻辑元素与执行位置

设一个张量的逻辑元素为 `A[i,j]`。源布局 `S` 和目标布局 `D` 都描述：某个 `(register, lane, warp)` 位置持有哪个 `(i,j)` 元素。其中 `register` 表示一个线程内部的**局部值槽位**，物理寄存器编号由后续后端分配。

目标位置 `p` 要取得的来源 `q` 满足：

```text
目标位置 p ── D ──→ 逻辑元素 (i,j)
源位置   q ── S ──→ 同一个逻辑元素 (i,j)

因此：S(q) = D(p)
```

对于没有副本的布局，来源映射就是 `q = S⁻¹(D(p))`。转换后 `A[i,j]` 的值保持原样，改变的是持有它的线程和局部槽位。矩阵转置则改变逻辑坐标的对应关系，例如输出 `B[j,i] = A[i,j]`；两者可以在同一程序里出现，各自承担一项工作。

源码的 [`minimalCvtLayout`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1274) 先构造这个来源映射：

```cpp
auto comp = dstLayout.invertAndCompose(srcLayout);
```

随后尝试移除保持不变的执行维度，顺序从 `block`、`warp` 到 `lane`、`register`。例如，来源与目标的 block、warp、lane 都相同，只剩槽位变化，转换就缩小为线程内重排。这样，后续指令选择可以直接依据剩余的通信范围。

### 1.2 从转换范围选择实现

[`ConvertLayoutOpConversion::matchAndRewrite`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L37) 根据剩余维度分流：

| 来源映射中还需要变化的维度 | lowering 的处理 | 需要付出的工作 |
|---|---|---|
| 无 | 直接使用输入值 | 消去转换 |
| `register` | `transferWithinThread` | 重新组织局部 SSA 值 |
| `register`、`lane` | 评估 warp 交换；选择 shuffle 或 shared | 选择值、交换值，或临时存取 |
| 包含 `warp` | `transferSwizzlingLocalMem` | shared 写入、跨 warp 同步、shared 读取 |

GPU 的线程各自持有局部值。重新排列同一线程的值时，编译器已经拥有全部输入；跨线程时，生成的程序必须执行通信。warp 内的选择还涉及成本：复杂的值排列可能需要多轮 shuffle 和选择指令，shared 中转是另一种实现方案。

下面各例都使用一个 CTA、32 个 lane 一组的 warp 和 `f32` 元素。输入是已经带布局的 TTGIR，经过 shared 分配和 LLVM lowering，再离线生成 `sm_89` PTX：

```text
带源、目标编码的 ttg.convert_layout
                  ↓
shared allocation：确定临时区容量和偏移
                  ↓
ConvertLayout lowering：局部重排 / shuffle / shared 读写与同步
                  ↓
LLVM 后端：优化局部代码并生成 PTX
```

实验中的完整 kernel 都执行 `Y[i,j] = X[i,j]`：从连续的行主序输入读取，转换已读入值的布局，再按同样的逻辑坐标写到独立输出。两端地址分别用各自的编码构造，因此 kernel 中只有一条需要研究的 `convert_layout`。完整输入和产物在文末提供。

## 2. 线程内转换：重新组织局部值

### 2.1 同一线程持有相同元素，槽位顺序不同

先看 `2×64` 张量，一个 warp，每个线程持有四个值。两种 Blocked 编码仅有 `order` 不同：

```mlir
#src = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
```

用 `r` 表示局部槽位、`l` 表示 lane，两种布局对应：

```text
S(r,l) = (r // 2, 2*l + r % 2)
D(r,l) = (r % 2,  2*l + r // 2)
```

以 lane 0 为例：

| 槽位 | 转换前 | 转换后 | 应取的源槽位 |
|---|---|---|---|
| 0 | `A[0,0]` | `A[0,0]` | 0 |
| 1 | `A[0,1]` | `A[1,0]` | 2 |
| 2 | `A[1,0]` | `A[0,1]` | 1 |
| 3 | `A[1,1]` | `A[1,1]` | 3 |

所有 lane 都执行同一种槽位排列 `[0,2,1,3]`。所需值始终由当前线程持有，所以这次转换只需要改变后续计算引用哪个局部值。

### 2.2 从来源映射生成 LLVM 值

[`transferWithinThread`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L90) 的核心实现是：

```cpp
auto inVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
SmallVector<Value> outVals(conversion.getInDimSize(kRegister));
for (int i = 0; i < outVals.size(); i++) {
  auto srcIdx = conversion.apply({{kRegister, i}}).begin()->second;
  outVals[i] = inVals[srcIdx];
}
```

`adaptor.getSrc()` 是输入张量已经 lower 后的表示。这个例子中，一个线程的四个 `f32` 值放在 LLVM struct 的四个字段里。`unpackLLElements` 取得这些 SSA 值；循环对每个目标槽位求来源，最后再将 `outVals` 打包为结果。

为看清这一步，实验还生成了只接受、返回分布式张量的 `@convert` 设备函数。它的[实际 lowering 结果](../../../../../examples/triton/results/layout_conversion/thread/conversion_lowered.mlir)包含：

```mlir
%0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32, f32, f32)>
%1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32, f32, f32)>
%2 = llvm.extractvalue %arg0[2] : !llvm.struct<(f32, f32, f32, f32)>
%3 = llvm.extractvalue %arg0[3] : !llvm.struct<(f32, f32, f32, f32)>
%4 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
%5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(f32, f32, f32, f32)>
%6 = llvm.insertvalue %2, %5[1] : !llvm.struct<(f32, f32, f32, f32)>
%7 = llvm.insertvalue %1, %6[2] : !llvm.struct<(f32, f32, f32, f32)>
%8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(f32, f32, f32, f32)>
```

关键变化在 `%6` 和 `%7`：结果字段 1 使用输入字段 2，结果字段 2 使用输入字段 1。这里操作的是编译期 SSA 引用，LLVM aggregate 用来组织值；后端可以将这些引用直接接到使用处。

完整 copy kernel 的 PTX 中没有 shuffle、shared 存取或屏障，shared 容量为 0。输入读取和输出写回仍按各自布局生成 global 指令。局部重排本身消除了通信需求，而两端的访存效率仍由各自的地址分布决定。

## 3. warp 内转换：选择与 shuffle

### 3.1 将“每线程一行”改成“每线程两行的一列”

现在处理 `32×2` 张量，一个 warp，每个线程持有两个值。下面是实验生成的完整最小[转换函数](../../../../../examples/triton/results/layout_conversion/warp/conversion_only.mlir)：

```mlir
#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=1:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func private @convert(%v: tensor<32x2xf32, #src>) -> tensor<32x2xf32, #dst> {
  %r = ttg.convert_layout %v : tensor<32x2xf32, #src> -> tensor<32x2xf32, #dst>
  tt.return %r : tensor<32x2xf32, #dst>
 }
}
```

源布局让 lane `l` 持有第 `l` 行的两个元素。目标布局让相邻的两个 lane 分别持有同一组两行的第 0、1 列：

```text
S(r,l) = (l, r)
D(r,l) = (2*(l // 2) + r, l % 2)

目标槽位 (r,l) 的来源：
source_register = l % 2
source_lane     = 2*(l // 2) + r
```

例如，目标 lane 0 的槽位 1 需要 `A[1,0]`，它原来在 lane 1 的槽位 0。目标 lane 1 的槽位 0 需要 `A[0,1]`，它原来在 lane 0 的槽位 1。

![相邻两个 lane 通过一次 shuffle 交换所需元素](./images/layout_conversion_shuffle.svg)

图中每对 lane 都有两个元素留在原线程，两个元素交换线程。整个 warp 包含 16 对这样的 lane；同一组指令同时完成所有配对的交换。

### 3.2 一次 shuffle 为什么需要三次 select

`shuffle` 让每个 lane 从另一个 lane 取得一个值。但每个 lane 有两个输入值，必须先决定把哪一个拿来交换：偶数 lane 发送槽位 1，奇数 lane 发送槽位 0。取得对方的值后，再放入正确的目标槽位。

按执行顺序看：

| 步骤 | lane 0 | lane 1 |
|---|---|---|
| 原始局部值 `v0,v1` | `A[0,0], A[0,1]` | `A[1,0], A[1,1]` |
| 选择发送值 | `v1 = A[0,1]` | `v0 = A[1,0]` |
| 从 `lane XOR 1` 取得值 | 收到 `A[1,0]` | 收到 `A[0,1]` |
| 组成结果 `out0,out1` | `v0, 收到的值` | `收到的值, v1` |

来源映射交换了 `register` 的第 0 位与 `lane` 的第 0 位。源码将这种同时改变两类坐标的交换称为 mixed transposition。这个例子只有一次这样的交换，满足 warp shuffle 路径的选择条件，并进入 [`transferWithinWarpShipImpl`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L541)。对应的 `f32` 分支为：

```cpp
Value valToShip = b.select(lBitOff, v1, v0);
Value shippedVal =
    targetInfo.shuffleXor(rewriter, loc, valToShip, (1 << lIdx));
outVals[r0] = b.select(lBitOff, v0, shippedVal);
outVals[r1] = b.select(lBitOff, shippedVal, v1);
```

这里 `lBitOff` 判断 lane 的第 0 位是否为 0，`lIdx=0`，所以交换距离为 `1`。三个 `select` 分别决定发送值、结果槽位 0、结果槽位 1。它们是对值的选择，整个 warp 按同一条指令路径执行。

### 3.3 实际 LLVM 与 PTX

在[设备函数的 lowering](../../../../../examples/triton/results/layout_conversion/warp/conversion_lowered.mlir)中，可以看到这条交换指令：

```mlir
%16 = nvvm.shfl.sync bfly %15, %14, %12, %13 : i32 -> i32
```

其中 `%14` 是待发送浮点值转换成的 32 位比特表示，`%12=1` 指定 XOR 距离，`%13=31` 指定完整 warp 范围，`%15=-1` 是全部 lane 参与的掩码。前后的 `bitcast` 保留浮点值的比特；这次通信没有执行浮点运算。

完整 [copy kernel 的 PTX](../../../../../examples/triton/results/layout_conversion/warp/kernel.ptx.txt)中，提取与值选择和交换有关的指令后得到：

```ptx
selp.b32 %r9, %r2, %r1, %p1;
shfl.sync.bfly.b32 %r10, %r9, 1, 31, -1;
selp.b32 %r4, %r10, %r2, %p1;
selp.b32 %r3, %r1, %r10, %p1;
```

`%p1` 对偶数 lane 为真，`%r1/%r2` 对应 `v0/v1`，`%r3/%r4` 对应转换后的两个槽位。`bfly` 的来源 lane 为当前 lane 与给定距离异或后的结果；参与的 lane 必须共同执行这次交换。[PTX shuffle 说明](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-shfl-sync)

这个例子的通信成本是一条 shuffle 和三条选择指令，shared 容量为 0。它比线程内重排多了跨 lane 的数据依赖，但省去了临时区读写。

## 4. 跨 warp 转换：通过 shared 交接

### 4.1 从 warp 分行改为 warp 分列

把张量改为 `64×2`，使用两个 warp，每个线程仍持有两个值：

```mlir
#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [1, 0]}>
```

令 `w` 为 warp 编号，映射变为：

```text
S(r,l,w) = (32*w + l, r)
D(r,l,w) = (32*r + l, w)
```

源 warp 0 持有前 32 行的两列，源 warp 1 持有后 32 行的两列。目标 warp 0 要取得整张量的第 0 列，目标 warp 1 要取得第 1 列。因此来源映射交换了 `register` 和 `warp`：

```text
source_register = target_warp
source_lane     = target_lane
source_warp     = target_register
```

例如，`A[37,0]` 原来由 warp 1、lane 5、槽位 0 持有，目标要求它到 warp 0、lane 5、槽位 1。warp 内 shuffle 的通信范围到不了另一个 warp，lowering 选择 shared 中转。

### 4.2 两端怎样找到同一 shared 地址

shared 是 CTA 内线程可共同访问的片上存储。源线程先把各自的值写进去，目标线程再按照目标布局取回。要让两端对上，编译器为临时区选择一个共同的地址布局。

[`transferSwizzlingLocalMemImpl`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L110) 结合源、目标布局、元素位宽和 shared bank 结构，调用 `optimalSwizzlingLdSt` 选择临时区布局。该布局既要让两端正确交换数据，也要安排合适的 shared 访问方式。

本例实际生成的临时区按列存放：

```text
逻辑元素 A[i,j] 的 shared 元素偏移 = 64*j + i
字节偏移 = 4*(64*j + i)
```

将源、目标布局分别代入，就得到每个线程的写、读地址：

```text
源线程的写地址：4*(64*r + 32*w + l)
目标线程的读地址：4*(64*w + 32*r + l)
```

追踪刚才的 `A[37,0]`：源线程 `(r=0,l=5,w=1)` 写到 `4*(0+32+5)=148` 字节；目标线程 `(r=1,l=5,w=0)` 从 `4*(0+32+5)=148` 字节读取。线程坐标发生了变化，访问的 shared 位置仍对应同一个逻辑元素。

![两个 warp 经 shared 临时区交换元素，写地址与读地址在同一逻辑元素上相等](./images/layout_conversion_shared.svg)

这正是来源映射在存储路径中的用法。直接通信需要回答“找哪个线程”，shared 路径则把它拆成“源线程写到哪里、目标线程从哪里读”。源码中负责构造两端映射的两行是：

```cpp
auto totalStoreCvt = srcLayout.invertAndCompose(smem);
auto totalLoadCvt = invertAndComposeBlockLocal(smem, dstLayout);
```

`smem` 描述临时区位置与逻辑元素的关系。第一行得到源执行位置到临时区位置的映射；第二行得到目标执行位置到临时区位置的映射。随后生成的地址指令，将每个线程的 lane、warp 和槽位代入这些关系。

### 4.3 分配、写入、等待与读取

LLVM lowering 开始前，[NVIDIA shared 分配分析](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Allocation.cpp#L46)计算所需空间，并把临时区偏移附到操作上。本例的 [allocated.mlir](../../../../../examples/triton/results/layout_conversion/shared/allocated.mlir) 中，module 的 `ttg.shared` 为 `512` 字节，转换的 `allocation.offset` 为 `0`。128 个 `f32` 元素恰好占用这 512 字节。

lowering 读取分配结果，生成写入和读取。摘取[真实 PTX](../../../../../examples/triton/results/layout_conversion/shared/kernel.ptx.txt)里的 shared 通信指令：

```ptx
st.shared::cta.b32 [ %r1 + 0 ], %r2;
st.shared::cta.b32 [ %r3 + 0 ], %r4;
bar.sync 0;
ld.shared.b32 %r5, [%r17];
ld.shared.b32 %r6, [%r17+128];
```

这里一个线程依次写出自己的两个值，再读入目标布局要求的两个值。地址与上一节的公式直接对应：

| PTX 地址 | 相对 shared 基址的字节偏移 | 对应槽位 |
|---|---|---|
| `%r1` | `4*(32*w+l)` | 源槽位 0 |
| `%r3` | `4*(32*w+l)+256` | 源槽位 1 |
| `%r17` | `4*(64*w+l)` | 目标槽位 0 |
| `%r17+128` | `4*(64*w+l)+128` | 目标槽位 1 |

写入之后的 `bar.sync 0` 让 CTA 中参与的线程完成交接：读取阶段开始时，所需生产者已经写完。这样，warp 0 才能安全地读到 warp 1 产生的元素。

该转换增加了 shared 写读和一次 CTA 屏障，数据在片上交换。global load/store 是 copy kernel 原本的输入输出，转换用的临时区具有独立的地址和生命周期。

### 4.4 分批复用临时区

扩大张量后，可以分批传递数据，让多批元素共用一块临时区。继续使用上面的两种编码和两个 warp，将形状改为 `512×2`，实际结果如下：

| 条件 | `64×2` | `512×2` |
|---|---:|---:|
| 全部元素的字节数 | 512 | 4096 |
| 每线程局部值个数 | 2 | 16 |
| shared 临时区 | 512 B | 2048 B |
| 中转批次 | 1 | 2 |
| CTA 屏障 | 1 | 3 |

对于 `512×2`，编译器将每个线程的 16 个值分成两批，每批 8 个值。64 个线程一批共写出 `64×8×4=2048` 字节。读取第一批之后，同一块空间再用于第二批。

下面是 [512×2 实际 PTX](../../../../../examples/triton/results/layout_conversion/shared_repeated/kernel.ptx.txt) 中完整的 shared 读写序列：

```ptx
st.shared::cta.v4.b32 [ %r1 + 0 ], { %r2, %r3, %r4, %r5 };
st.shared::cta.v4.b32 [ %r6 + 0 ], { %r7, %r8, %r9, %r10 };
bar.sync 0;
ld.shared.v4.b32 {%r19, %r21, %r23, %r25}, [%r45];
ld.shared.v4.b32 {%r20, %r22, %r24, %r26}, [%r45+512];
bar.sync 0;
st.shared::cta.v4.b32 [ %r1 + 0 ], { %r11, %r12, %r13, %r14 };
st.shared::cta.v4.b32 [ %r6 + 0 ], { %r15, %r16, %r17, %r18 };
bar.sync 0;
ld.shared.v4.b32 {%r27, %r29, %r31, %r33}, [%r45];
ld.shared.v4.b32 {%r28, %r30, %r32, %r34}, [%r45+512];
```

`v4.b32` 每条指令处理四个 32 位值。因此每批两条 store 写出八个值，两条 load 读回八个值。第一、第三道屏障保证“本批写完后才能读”；中间的第二道屏障保证“上一批全部读完后才能覆盖”。两种依赖分别是写后读和读后写。

源码在 [`nReps` 循环](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L230)中明确安排了这两个位置：

```cpp
for (int i = 0; i < nReps; ++i) {
  if (i > 0)
    emitBarrier();
  auto tileInVals =
      ArrayRef<Value>(permutedInVals).slice(i * tileSize, tileSize);
  // Store
  lowerLdStShared(loc, ctx, storeCvt, tileInVals, llvmElemTy, smemBase,
                  /*paddingShifts=*/{}, affineOffset, maskSpanAffineOffset,
                  rewriter, targetInfo);
  emitBarrier();
  // Load
  auto tileOutVals = lowerLdStShared(
      loc, ctx, loadCvt, {}, llvmElemTy, smemBase, /*paddingShifts=*/{},
      affineOffset, maskSpanAffineOffset, rewriter, targetInfo);
  llvm::append_range(outVals, tileOutVals);
}
```

第一批开始前尚未使用临时区，所以 `i=0` 跳过循环顶部的屏障。第二批开始时，顶部屏障保护第一批未完成的读取。每批 store 后都有一道屏障，保护接下来的 load。

`nReps` 来自共同临时布局的分解：编译器把可分批处理的部分提出，形成每批的地址映射和局部值集合。分配分析相应地按“总元素数除以批次数”计算该 CTA 的 scratch 容量。分批降低了同时占用的 shared 空间，同时增加了复用边界上的等待；具体批次由两端布局、元素位宽和目标访存形式共同决定。

## 5. warp 内也可以选择 shared

### 5.1 通信范围与实现成本

第 3 节只交换一个 register 位和一个 lane 位，较容易用一次 shuffle 完成。更复杂的转换可能需要多次这种交换，每轮还要选择发送值和整理接收值。

[`cvtNeedsWarpShuffle`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1311) 的默认选择条件是：

```cpp
if (to_vector(layout.getOutDimNames()) ==
    SmallVector<StringAttr, 2>{kRegister, kLane}) {
  auto factors = getWarpLayoutConvertDecomposition(srcTy, dstTy, 32);
  return (factors.mixedTranspositions.size() < 2);
}
return false;
```

`getWarpLayoutConvertDecomposition` 将转换拆成 register 内排列、lane 内排列，以及跨两类坐标的 mixed transposition。这里先确认转换只涉及 register/lane，再要求 mixed transposition 少于两次。这个启发式限制了复杂 warp 交换的指令开销；选择 shared 后，成本转为临时存储读写和同步。

### 5.2 一个实际的 shared 分支

考虑 `16×16`、一个 warp 的两种布局：

```mlir
#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
```

每个线程持有八个值。源布局的 register 位分别负责列方向的 `1、2` 和行方向的 `8`；目标布局的 register 位分别负责行方向的 `1、2` 和列方向的 `8`。多组原本由局部槽位表示的坐标需要交给 lane，warp 交换分解超过上述阈值。

实际 [PTX](../../../../../examples/triton/results/layout_conversion/warp_shared/kernel.ptx.txt) 使用 1024 字节 shared：每个线程执行八条标量 shared store、一道 `bar.warp.sync -1`、八条标量 shared load。转换始终发生在同一个 warp 内，因而可以将同步范围限制在 warp。

这项范围选择由 [`isCvtDimSync`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1336) 提供判断，lowering 按结果生成屏障：

```cpp
auto emitBarrier = [&]() {
  if (isWarpSync) {
    targetInfo.warpSync(loc, rewriter);
  } else if (isBlockSync) {
    targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
  } else {
    targetInfo.clusterBarrier(loc, rewriter, sourceOp);
  }
};
```

第 4 节的消费者需要另一 warp 写入的数据，所以使用 CTA 屏障；本例的每次交换都能在 warp 内完成，使用 warp 屏障。`bar.warp.sync` 同时提供参与线程间的等待与内存顺序保证。[PTX warp barrier 说明](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar-warp-sync)

## 6. 转换成本怎样影响上游布局选择

将实际产物放在一起，可以看到同一条 `convert_layout` 对应的不同工作量。表中指令数是各 copy kernel PTX 中静态出现的通信指令数；括号中的 `v4` 表示每条 shared 指令处理四个值。

| 案例 | 形状 / warp 数 | shared | shuffle | shared store / load | 屏障 |
|---|---|---:|---:|---:|---|
| `thread` | `2×64` / 1 | 0 | 0 | 0 / 0 | 0 |
| `warp` | `32×2` / 1 | 0 | 1 | 0 / 0 | 0 |
| `shared` | `64×2` / 2 | 512 B | 0 | 2 / 2 | 1 次 CTA |
| `warp_shared` | `16×16` / 1 | 1024 B | 0 | 8 / 8 | 1 次 warp |
| `shared_repeated` | `512×2` / 2 | 2048 B | 0 | 4 / 4（v4） | 3 次 CTA |

上游希望选择适合访存或计算的布局，转换为不同需求提供连接。例如 Coalesce 改善 global load 的地址分布后，后面的计算可能继续使用旧布局，于是需要一次转换。此时完整的代价包括：访存节省了多少事务，转换增加多少通信，shared 占用是否影响并发，以及值的活跃范围是否增长。

另一个选择是让后面的计算直接使用新的布局，或者把较便宜的计算移到所需布局下重新生成。这样，某些转换可以在进入 lowering 前消失。下一篇[布局传播、转换消除与重算](../analysis/layout_propagation.md)讨论的就是这项优化：沿生产者和消费者调整布局，让整个程序支付更少的转换成本。本篇所解释的 lowering，则负责将最终保留的转换正确执行出来。

## 7. 观察与修改

### 7.1 复现入口

四份输入与关键产物对应如下。每个输入都是可直接交给 `triton-opt` 的完整 TTGIR copy kernel。

| 输入 | 重点查看的产物 |
|---|---|
| [thread.mlir](../../../../../examples/triton/layout_conversion/thread.mlir) | [局部值重排的 LLVM dialect](../../../../../examples/triton/results/layout_conversion/thread/conversion_lowered.mlir) |
| [warp.mlir](../../../../../examples/triton/layout_conversion/warp.mlir) | [来源坐标](../../../../../examples/triton/results/layout_conversion/warp/mapping.txt)、[PTX](../../../../../examples/triton/results/layout_conversion/warp/kernel.ptx.txt) |
| [shared.mlir](../../../../../examples/triton/layout_conversion/shared.mlir) | [分配结果](../../../../../examples/triton/results/layout_conversion/shared/allocated.mlir)、[PTX](../../../../../examples/triton/results/layout_conversion/shared/kernel.ptx.txt) |
| [warp_shared.mlir](../../../../../examples/triton/layout_conversion/warp_shared.mlir) | [通信指令摘要](../../../../../examples/triton/results/layout_conversion/warp_shared/summary.txt) |
| [512×2 对照输入](../../../../../examples/triton/results/layout_conversion/shared_repeated/input.mlir) | [分批通信指令](../../../../../examples/triton/results/layout_conversion/shared_repeated/summary.txt) |

在 blog 根目录、已配置 Triton 3.8.0 和原生 `triton-opt` 的 Python 环境中运行：

```bash
python examples/triton/layout_conversion/observe.py warp shared
```

[observe.py](../../../../../examples/triton/layout_conversion/observe.py)保存原生布局映射、shared 分配后的 IR、lowering 后的 IR、LLVM IR 和 PTX，并打印通信指令与 shared 容量。新结果位于 `examples/triton/runs/layout_conversion/`。它还生成小型转换函数，便于单独看局部值如何打包和交换。

只观察 shared 分配和 LLVM lowering 时，可以直接执行：

```bash
../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/layout_conversion/shared.mlir \
  '--allocate-shared-memory-nv=compute-capability=89 ptx-version=88' \
  '--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88' \
  --reconcile-unrealized-casts --verify-each
```

### 7.2 两个局部修改

将输入副本保存在 `examples/triton/runs/layout_conversion/`，用同一个入口观察修改结果：

```bash
python examples/triton/layout_conversion/observe.py \
  --input examples/triton/runs/layout_conversion/edited.mlir \
  --output examples/triton/runs/layout_conversion/edited-result
```

1. **扩大跨 warp 转换。** 从 `shared.mlir` 复制输入，将 `64×2` 改为 `128×2`，同步修改第 0 维 range、slice 类型和二维张量类型；保持两种编码、两个 warp 和行主序 copy 含义不变。先推导每个线程现在持有哪些元素，再检查 `mapping.txt`、shared 容量、向量 shared 指令和屏障数。它是否像 `512×2` 那样分成两批？
2. **统一两端布局。** 从 `warp.mlir` 复制输入，将 `#dst` 的参数改为与 `#src` 相同，保持张量形状和逻辑读写坐标不变。预测转换的通信指令，再检查 PTX。除了 shuffle，global store 的形式发生了什么变化？

## 8. 版本与验证范围

上述结果使用 Triton **3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`**、匹配的原生 `triton-opt` 和 NVIDIA `sm_89` 后端。各组 [`report.json`](../../../../../examples/triton/results/layout_conversion/warp/report.json)记录输入、命令、工具哈希、布局映射检查和编译产物。

这些例子从指定 TTGIR 直接进入 LLVM 与目标代码生成阶段，保留需要研究的源、目标布局；未重新执行上游 TTGIR 布局优化。实验完成了原生 IR 验证、布局位置穷举和离线编译，未执行 GPU 数值或性能测量。表中的指令数量用于解释实现，性能比较需要固定同一工作负载后在设备上计时。

本篇展开单 CTA、无元素副本的 `f32` Blocked 转换。实际实现还处理重复元素、低位宽打包、指针值和跨 CTA 通信；有副本时，同步范围还需考虑去重后的写入者。warp shuffle 阈值是此版本的默认策略，函数属性也可指定强制使用 shuffle。shared swizzle 的一般构造留在[片上 shared 布局](./shared.md)展开。
