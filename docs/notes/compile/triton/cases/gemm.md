---
order: 20
title: GEMM：布局、矩阵指令与流水贯通
---

# GEMM：布局、矩阵指令与流水贯通

矩阵乘已经把前面几组机制放到了同一条数据路径上：global 中的 A/B 元素要进入 shared，按矩阵指令要求分到线程，更新长期保存的 acc，最后转换成适合写回的分工。沿 K 的下一块数据，还要在当前计算期间提前准备。

这一篇从一个完整分块 GEMM 出发，追踪**算法分块 → 访存与矩阵布局 → 两层预取 → 指令与写回 → 资源和耗时**。同一个实现同时产生真实阶段 IR 和可运行 kernel，便于看清各个 Pass 的选择怎样共同影响结果。

## 1. 算法分块规定每个 program 的工作

### 1.1 计算关系与完整实现

A 是行主序 `M×K` FP16 矩阵，B 是行主序 `K×N` FP16 矩阵，C 用 FP32 保存结果。一个 program 负责 `BM×BN` 输出，沿 K 每次处理 32 项。可选后处理为按列加 FP32 bias，再做 ReLU。

分块循环始终保存同一项不变量：处理到 K 轴位置 $k_0$ 时，块内每个有效输出的累加器包含此前所有乘积，

```text
acc[i,j] = Σ A[i,k] × B[k,j],  0 ≤ k < k₀
```

下一轮只加入 $[k_0,\min(k_0+BK,K))$ 的贡献，末轮之外的位置用零补齐。循环结束时得到完整的 K 轴归约，随后才能施加依赖最终结果的 ReLU。流水可以提前准备未来输入，布局可以改变由哪个线程保存部分和；这些实现变化都要保持输出坐标与已累加范围的对应。浮点实现还需按约定的精度检查重分组带来的舍入。

[实验的实际 kernel](../../../../../examples/triton/gemm_pipeline/kernel.py)如下：

```python
@triton.jit
def matmul(a, b, bias, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, EPILOGUE: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, 32)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, 32):
        k = start + r
        av = tl.load(a + m[:, None] * K + k[None, :],
                     (m[:, None] < M) & (k[None, :] < K), other=0)
        bv = tl.load(b + k[:, None] * N + n[None, :],
                     (k[:, None] < K) & (n[None, :] < N), other=0)
        acc = tl.dot(av, bv, acc)
    if EPILOGUE:
        bias_value = tl.load(bias + n, n < N, other=0)
        acc = tl.maximum(acc + bias_value[None, :], 0)
    tl.store(c + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))
```

启动网格为 `(ceil(M/BM), ceil(N/BN))`。两个 program ID 选择输出块的行、列位置；广播后的 m/k 生成 A 的指针矩阵，k/n 生成 B 的指针矩阵。acc 在 K 循环中保留，完整归约结束后写出一次。

算法作者在这里已经决定了输出块和 K 循环。编译器接到这些块表达式后，继续安排线程分工、目标矩阵指令与搬运流水。

### 1.2 复用收益和累加器成本

对任意一个完整的 `BM×BN×BK` 块，FP16 输入需要 $2BK(BM+BN)$ 字节，计算量为 $2BM\,BN\,BK$ FLOPs。两者之比为 $BM\,BN/(BM+BN)$：扩大 M/N 输出块可以增加输入复用；单独扩大 BK 则主要减少 K 循环次数、改变搬运和流水粒度，同时增大一轮输入缓冲。FP32 累加器占 $4BM\,BN$ 字节的逻辑值，与 BK 无关。实际寄存器和 shared 需求还要加上地址、片段、预取及同步状态。

主例设置 `BM=32、BN=64`。每个 K 块读取 `32×32` 个 A 和 `32×64` 个 B，更新 `32×64` 个 C。每个 A 元素参与 64 个输出列的计算，每个 B 元素参与 32 个输出行。

忽略缓存、尾部和最后写回，单块的输入字节与计算量为：

```text
bytes = 2 × (32×32 + 32×64) = 6144
FLOPs = 2 × 32 × 64 × 32 = 131072
```

输入复用对应约 21.3 FLOP/输入字节。改为 `64×128` 时，这个比值翻倍至约 42.7；同时 acc 从 2048 个 FP32 元素变为 8192 个。对同样 128 个线程，平均累加器份额从每线程 16 个值增加到 64 个值。

因此扩大输出块同时改变两件事：一份输入参与更多计算，更多部分结果需要长期保存。后面的资源与计时对照会同时检查这两项变化。

## 2. 一块 GEMM 怎样通过编译流水

用于展示 IR 的矩阵大小为 `M=64、N=128、K=128`，主配置为 `32×64` 输出块、4 warp、3 阶段。grid 为 `2×2`，每个 program 处理四个 K 块。输入基址保证 16 字节对齐。

[原生观察脚本](../../../../../examples/triton/gemm_pipeline/kernel.py)按固定后端的相关 Pass 顺序保留以下产物；完整后端结果另存为 `ttgir.mlir`：

| 阶段 | 当前程序表达了什么 | 主要决定与产物 |
|---|---|---|
| TTIR | 指针块、mask、一个循环内 dot | [ttir.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/ttir.mlir) |
| 初始 TTGIR 与 Coalesce | 块元素分到线程，读取方向得到调整 | [initial.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/initial.mlir)、[coalesced.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/coalesced.mlir) |
| 矩阵加速与布局清理 | acc 与 A/B 采用矩阵指令分工 | [mma.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/mma.mlir)、[prepared.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/prepared.mlir) |
| 软件流水 | load 与 dot 分到不同阶段，形成 shared 多缓冲与跨轮状态 | [scheduled.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/scheduled.mlir)、[expanded.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/expanded.mlir) |
| 片段预取与后续整理 | K=32 的 dot 拆成两段 K=16，提前读下一轮片段 | [prefetched.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/prefetched.mlir)、[ttgir.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/ttgir.mlir) |
| 存储与指令 lowering | shared 偏移、同步、ldmatrix、MMA 和 store | [allocated.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/allocated.mlir)、[lowered.mlir](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/lowered.mlir)、[kernel.ptx](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/kernel.ptx) |

这张表中的变化有明确的依赖：访存分析提供搬运宽度，矩阵布局规定消费片段，流水利用二者安排未来输入，shared 分配和同步再落实实际访问。

## 3. 从访存分工到矩阵分工

### 3.1 A/B 的连续方向

对行主序输入，A 沿 k 连续，B 沿 n 连续。主例经过 Coalesce 后，两路布局的基本连续块都是 8 个 FP16 元素：

```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
```

A 的 `32×32` 读取使用 `#blocked2`，B 的 `32×64` 使用 `#blocked1`。两者都优先分布第二维，但形状不同，线程铺法也不同。8 个 FP16 占 16 字节；对齐、连续性和 mask 允许时，后续可以用 16 字节复制。

这一步解决的是输入如何由线程读取。MMA 要求的 A/B 片段另有规定，需要下一步协调。

### 3.2 MMA 结果布局和 warp 分工

`AccelerateMatmul` 为 FP16 输入、FP32 累加选择 MMA v2。真实结果编码为：

```mlir
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
```

[warp 选择实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/Dialect.cpp)按 M/N 剩余重复次数分配 warp。对 `32×64` 输出，指令基本块为 `16×8`，初始重复次数是 `[2,8]`：

| 步骤 | warp 划分 | 剩余重复次数 |
|---|---|---|
| 初始 | `[1,1]` | `[2,8]` |
| 先分给 N | `[1,2]` | `[2,4]` |
| 再分给 N | `[1,4]` | `[2,2]` |

每个 warp 负责两组 M tile、两组 N tile。K=32 又包含两个 K=16 片段，因此每轮每 warp 执行 `2×2×2=8` 次 `m16n8k16`。

刚完成矩阵加速时，Pass 会在旧布局和新布局之间插入转换；随后布局清理把循环携带的 acc 也改成 MMA 编码。这样四轮 K 累加可以持续使用矩阵片段，直到最终输出才转成写回布局。[矩阵指令选择章节](../codegen/matrix.md)给出了这项改写的源码与一般条件。

### 3.3 一个输出值的归属

取 program `(0,0)` 的 `C[0,0]`。它在第一轮 dot 中累加 k=0..31，在后面三轮继续累加 k=32..127。MMA v2 中，它对应 warp 0、lane 0 的第一个累加槽；同一槽的更新值沿循环回边传到下一轮。

转换发生时，改变的是持有该元素的线程和局部槽，逻辑坐标一直是 `(0,0)`。因此可以用同一个 C 元素贯穿 TTIR 的 acc、TTGIR 的 MMA 编码和 PTX 的累加寄存器，最后核对 global 中的写回位置。

## 4. global 预取与 shared 片段预取

### 4.1 三阶段安排产生两套输入槽

`AssignLatencies` 与 `ScheduleLoops` 将两路 load 放在 stage 0，dot 放在 stage 2。缓冲构造和展开使当前计算使用第 t 块，同时准备第 t+2 块。两路输入各有两个槽，实际分配结果为：

```mlir
%30 = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
%31 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32x64xf16, #shared1, #smem, mutable>
```

A 两槽共 4096 字节，B 两槽共 8192 字节，合计 12288 字节。单阶段版本只有当前输入所需的 6144 字节。槽索引、token 轮转和尾部谓词的逐项推演见[流水展开](../scheduling/pipeline_expansion.md)。

对应 PTX 中，A 的一次异步复制为：

```ptx
cp.async.cg.shared.global [ %r17 + 0 ], [ %rd2 + 0 ], 0x10, %r18;
```

`0x10` 是 16 字节；最后的源字节数操作数用于处理有效性。复制组和 wait 管理 global 到 shared 的完成时机，CTA 屏障再协调线程间读取与覆盖。

### 4.2 Prefetch 进一步安排 shared 到寄存器

软件流水后，`expanded.mlir` 的每轮仍有一个 K=32 的 dot。完整 TTGIR 中却出现两个 K=16 的 dot。这来自 [Prefetch.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Prefetch.cpp)：它进一步把 shared 输入拆成较小片段，提前读取下一轮的开头部分。

当前 dot operand 的 `kWidth=2`。`getPrefetchWidth` 的判断是：

```cpp
if (kWidth == 0)
  return 256 / elementType.getIntOrFloatBitWidth();
return 8 * kWidth;
```

得到预取宽度 16。于是 A 的 `[32,32]` 分为两个 `[32,16]`，B 的 `[32,64]` 分为两个 `[16,64]`。循环组织变为：

```text
起步：从 shared 读取第 0 块的前半片段
每轮：
    取得当前块的后半片段
    前半片段 dot，更新 acc
    准备未来 global 输入；从 shared 读取下一块的前半片段
    后半片段 dot，继续更新 acc
    将下一块前半片段传给下一轮
```

拆出的第二个 dot 必须接收第一个 dot 的结果。实现中创建后续 dot 的核心连接为：

```cpp
newOp = builder.clone(*dot, mapping);
newOp->setOperand(0, aRem);
newOp->setOperand(1, bRem);
newOp->setOperand(2, prevDot->getResult(0));
prevDot = newOp;
```

这里的 `prevDot` 保持 K 片段的累加顺序。前半片段预取则成为额外的循环携带参数。两层预取服务不同路径：软件流水提前发起 global→shared 搬运，Prefetch 提前完成 shared→寄存器的片段准备。

### 4.3 目标指令怎样连接

完整 PTX 中先等待输入组，再通过 `ldmatrix` 从 shared 取得局部打包值。一条 A 片段读取为：

```ptx
ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r88, %r89, %r90, %r91}, [%r98+2048];
```

一条实际 MMA 为：

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 { %r172, %r173, %r174, %r175 }, { %r67, %r68, %r69, %r70 }, { %r71, %r72 }, { %r172, %r173, %r174, %r175 };
```

最后一组是旧累加器，第一组是新结果；后续 K 片段继续更新这组逻辑输出。循环体共有 8 条静态 MMA，与前面的 warp 重复次数推导一致。指令中的寄存器号由后续工具处理，元素与槽的对应依据见[矩阵片段](../layouts/matrix_fragments.md)。

## 5. 尾部与后处理改变哪些环节

### 5.1 三维尾部

取 `M=33、N=65、K=33`，仍使用 `32×64` 输出块。右下角 program `(1,1)` 负责行 32..63、列 64..127，其中只有 `C[32,64]` 有效。K 循环处理两块：0..31 全部有效，32..63 只有 k=32 有效。

A/B 的 mask 在加载前保护地址，并用零填充无效乘积；C 的 mask 最后只允许有效输出写回。这三处条件共同保持 `C[32,64]` 恰好累加 33 项。

尾部还改变了编译器可用的地址事实。A 行跨度是 33 个 FP16，B 行跨度是 65 个 FP16；即使基址对齐 16 字节，各行起点也会偏离这种对齐。在这份[实际 tail 产物](../../../../../examples/triton/results/gemm_pipeline/tail/ttgir.mlir)中，没有生成 `cp.async`，输入经过普通读取和 shared 准备。配置中的三阶段需要与实际分析和生成结果一起查看。

### 5.2 bias 和 ReLU 接在累加结果上

`EPILOGUE=True` 时，循环退出后加载列 bias，将其广播到 acc 的布局。完整 TTGIR 中的三条计算为：

```mlir
%89 = tt.broadcast %88 : tensor<1x64xf32, #mma> -> tensor<32x64xf32, #mma>
%90 = arith.addf %82#0, %89 : tensor<32x64xf32, #mma>
%91 = arith.maxnumf %90, %cst_11 : tensor<32x64xf32, #mma>
```

`%82#0` 是矩阵循环的 acc。加法和激活继续使用 MMA 分工，之后才执行输出转换和唯一的 `tt.store`。中间矩阵没有写到 global；相对“先存矩阵乘结果，再由另一个 kernel 读取并后处理”，省去一轮完整中间结果的读写及一次额外启动。

这一融合由源程序把后处理放在同一个 kernel 中表达，编译器负责让 bias、acc 和输出布局衔接。最后的 MMA→写回转换可能使用 shared scratch；[分配产物](../../../../../examples/triton/results/gemm_pipeline/tile32x64_s3/allocated.mlir)显示它在输入释放后复用偏移 0。

## 6. 寄存器、驻留与等待怎样共同影响速度

### 6.1 从局部复用到可执行工作

矩阵乘的配置需要同时安排两件事：让一份输入参与更多计算，以及让计算单元在等待期间仍有工作可做。扩大输出块提高 A/B 的复用，但增大长期保存的累加器；提前搬运下一块输入增加重叠机会，但需要更多缓冲和在途状态。每个 CTA 占用的寄存器与 shared，又决定其他 CTA 能否同时进入 SM。

这些选择最后汇合到硬件调度器：**已经驻留的 warp 中，有多少正好具备下一条指令需要的数据和执行条件？** 驻留量增加时，如果新进来的 warp 也在等待，发射端仍会缺少工作。反过来，一个 warp 内有更多独立计算、输入准备得更早，也可能用较少驻留量保持执行。

因此沿三个层次检查同一项改动：

| 层次 | 要回答的问题 | 对应证据 |
|---|---|---|
| 编译与资源 | 保留了哪些状态，放不下时怎样处理 | TTGIR、寄存器/shared/local 大小、SASS |
| 设备执行 | 实际驻留多少 warp，多少已就绪，等待哪条路径 | occupancy、eligible warp、发射与 stall 计数 |
| 完整工作 | 同样的矩阵乘用了多久 | 脱离 profiler 的交替计时 |

例如压低寄存器上限，可能同时让 occupancy 上升、让 local 读写增加。需要把两条变化都追到执行，才能判断这个配置是否值得采用。warp 的驻留、就绪和发射过程详见[硬件发射与依赖等待](../../../hardware/gpu/microarch/warp_issue.md)。

### 6.2 四种配置与最终资源

固定 `M=N=1024、K=512、BK=32`，FP16 输入、FP32 累加和输出，无后处理；四个 warp 共 128 线程。设备是 24 SM 的 RTX 4060 Laptop，目标 `sm_89`，Triton 3.8.0。比较以下四种配置；后面的短名称只用于这组表格。

| 名称 | 输出块与流水 | grid CTA 数 | 寄存器/线程 | shared/CTA | local/线程 | 最大 CTA/SM |
|---|---|---:|---:|---:|---:|---:|
| 小块单阶段 | 32×64，1 阶段 | 512 | 56 | 6144 B | 0 | 9 |
| 小块三阶段 | 32×64，3 阶段 | 512 | 48 | 12288 B | 0 | 7 |
| 大块三阶段 | 64×128，3 阶段 | 128 | 158 | 24576 B | 0 | 3 |
| 大块限 64 | 64×128，3 阶段，`maxnreg=64` | 128 | 64 | 24576 B | 688 B | 4 |

最大 CTA 数由驱动使用实际 cubin、128 线程和动态 shared 大小计算。每 SM 最多有 48 个 warp，所以四组资源允许的 occupancy 分别为 `9×4/48=75%`、58.33%、25%、33.33%。实际运行还受任务总量、启动和收尾影响。例如大块三阶段的全卡同时驻留上限为 `24×3=72` 个 CTA，而网格有 128 个 CTA，最后一批任务会留下部分空位。

扩大输出块使每线程平均承担的 FP32 累加元素从 `32×64/128=16` 增至 `64×128/128=64`，最终寄存器还包含地址、输入片段和临时值。限制到 64 后，ptxas 必须重新安排这些值的保存位置。所有资源、逐指令统计和两种种子的完整矩阵检查见[compile.json](../../../../../examples/triton/results/gemm_pipeline/device/compile.json)。

### 6.3 两条不同的编译变化

**改变流水阶段，先改变输入准备过程。** `AssignLoadLatencies` 根据可流水化的 load 链安排距离；直接加载的间接层数为 0，核心计算是：

```cpp
unsigned loadLatency = (numStages - 1) / (maxIndirectionLevel + 1);
for (auto [loadOp, dist] : loadOpToIndLevel) {
  opLatency[loadOp] = loadLatency;
}
```

三阶段给直接输入两级距离，随后调度、展开和预取共同形成前面 §4 的双槽搬运。[AssignLatencies 源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp#L65)读取的是 load 链和配置；最终资源要经过后续整条编译链才能确定。

在完整矩阵对应的 [TTGIR](../../../../../examples/triton/results/gemm_pipeline/device/tile32x64_s3/ttgir.mlir) 中，循环前已有 `ttg.async_copy_global_to_local` 和 `ttg.async_wait`，循环同时携带输入槽、token 和准备好的矩阵片段。实际 SASS 将输入路径区分得更清楚。以下摘录保留真实指令和地址，省略它们之间的其他指令：

```text
// 小块单阶段：global 先进入寄存器，再写 shared
/*0250*/ @!P0 LDG.E.128 R20, [R6.64] ;
/*03a0*/      STS.128 [R40+0x1000], R20 ;

// 小块三阶段：异步交付 shared，按组等待
/*0280*/      LDGSTS.E.BYPASS.128 [R38+0x2000], [R4.64], !P1 ;
/*02c0*/      LDGDEPBAR ;
/*04c0*/      DEPBAR.LE SB0, 0x2 ;
/*04e0*/      LDSM.16.MT88.4 R16, [R42] ;
/*04f0*/      LDSM.16.M88.4 R12, [R43+0x2000] ;
/*0570*/      HMMA.16816.F32 R8, R12, R16, RZ ;
```

两条路径都要提供 MMA 所需片段。单阶段的输入经过线程寄存器交给 shared，三阶段用异步搬运直接交付 shared，再取得矩阵片段。因此 shared 从一槽变两槽时，最终寄存器反而从 56 降到了 48。流水级数描述编排空间，具体占用取决于产生了什么指令和值。[单阶段 SASS](../../../../../examples/triton/results/gemm_pipeline/device/tile32x64_s1/kernel.sass.txt) · [三阶段 SASS](../../../../../examples/triton/results/gemm_pipeline/device/tile32x64_s3/kernel.sass.txt)

**改变 `maxnreg`，这组实验的差异落在目标分配。** CUDA 后端把选项写为模块属性 `ttg.maxnreg`，函数 lowering 将它带入 NVVM：

```cpp
if (Attribute maxnregAttr =
        funcOp.getParentOp()->getAttr(triton::gpu::AttrMaxRegistersName))
  newFuncOp->setAttr(NVVM::NVVMDialect::getMaxnregAttrName(), maxnregAttr);
```

这条属性最终成为 PTX 的 `.maxnreg 64`。[配置入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L260) · [函数 lowering](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/FuncOpToLLVM.cpp#L88)

大块的默认版和限 64 版，去掉这一条声明后，PTX **逐字相同**。接着用后端相同参数运行 `ptxas -v`，得到的 SASS 和资源也与 Triton 原始 cubin 一致。限 64 版报告：

```text
688 bytes stack frame, 892 bytes spill stores, 812 bytes spill loads
Used 64 registers, used 1 barriers, 688 bytes cumulative stack size
```

在其[SASS](../../../../../examples/triton/results/gemm_pipeline/device/tile64x128_cap64/kernel.sass.txt)中，同一局部偏移先保存 R7 的值，稍后恢复到 R0：

```text
/*0560*/ STL [R1+0xd0], R7 ;
/*0bc0*/ LDL R0, [R1+0xd0] ;
```

全函数共有 182 条 `LDL` 类、206 条 `STL` 类静态指令；默认版两类都为零。把这些指令的 2/4/8 B 操作宽度分别相加，恰好得到 812 B 和 892 B。688 B 描述每线程局部栈需要多大空间，812/892 B 描述这份编译代码中的 spill 访问；循环执行和不同线程会反复使用这些指令，下一节继续测量整次调用的访问工作。[ptxas 原始报告](../../../../../examples/triton/results/gemm_pipeline/device/tile64x128_cap64/ptxas.txt)

### 6.4 驻留增加后，local 路径发生了什么

Nsight Compute 与计时分开运行。每个配置独立采两轮；每次 application replay 都先执行十次相同 kernel，再采下一次，保留缓存，不修改时钟。`sm__warps_active` 给出实际活跃 warp 相对容量的比例；L1TEX 的 local load/store sector 则统计线程局部访存工作，每个 sector 为 32 B。

| 配置 | 理论 occupancy | 实测 occupancy | local 读 sector | local 写 sector |
|---|---:|---:|---:|---:|
| 小块单阶段 | 75% | 64.93–65.18% | 0 | 0 |
| 小块三阶段 | 58.33% | 52.21–53.64% | 0 | 0 |
| 大块三阶段 | 25% | 21.47% | 0 | 0 |
| 大块限 64 | 33.33% | 27.84–27.99% | 6,385,664 | 6,344,704 |

两轮 local 计数完全相同。限 64 版整次调用的 local 读写 sector 对应 `194.875 MiB + 193.625 MiB`。其中的值可以由缓存服务；要知道送到显存的字节数，还需另测下游流量。这个结果已经回答了当前问题：多驻留约三成 warp 的同时，硬件需要处理大量额外的保存与恢复访问。

这是三个不同尺度的量：每线程栈容量为 688 B，cubin 中有 388 条静态 local 访存指令，整次矩阵乘产生约 389 MiB 的 local sector 访问。拿其中一个量替代另一个，就会遗漏空间复用、循环重复或线程数量。

### 6.5 活跃 warp 中，哪些已经就绪

硬件调度器选择下一条指令时，既要有驻留 warp，也要等源操作数和执行条件满足。`eligible_warps_per_scheduler` 统计每个 SM 子分区每个活跃周期平均有多少 warp 可以发射；`issue_active_pct` 统计发射过指令的周期比例。Tensor Core 指令和普通指令的工作量不同，判断计算吞吐时还要结合指令组成与完成时间。

等待原因再解释哪些依赖拖住了 warp：long scoreboard 对应 L1TEX 的 local/global 等结果依赖，short scoreboard 常见于 shared 等 MIO 路径；barrier 对应等待同 CTA 的其他 warp。这些百分比以活跃 warp 周期为口径，描述各自运行时的状态分布。同一周期可以有 warp 在等待、另一个 warp 在计算。[Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons)

| 配置 | 就绪 warp/调度器 | 发射周期占比 | long scoreboard | short scoreboard | barrier |
|---|---:|---:|---:|---:|---:|
| 小块单阶段 | 0.23–0.25 | 12.14–12.33% | 26.37–26.60% | 4.89–5.03% | 20.22–20.66% |
| 小块三阶段 | 0.22–0.28 | 14.30–15.31% | 4.15–5.62% | 5.71–6.91% | 21.13–23.12% |
| 大块三阶段 | 0.16 | 12.11–12.15% | 4.99–5.03% | 0.39–0.43% | 12.07–13.04% |
| 大块限 64 | 0.08 | 6.48–6.51% | 59.45–60.43% | 2.61–2.79% | 7.47–7.62% |

小块三阶段把输入交付改成异步搬运和组等待，原来的 global load→寄存器消费者依赖发生了变化，long scoreboard 比例随之下降，发射周期占比上升。异步路径仍要执行 `DEPBAR` 与 CTA 交接，所以要沿生成程序解释各类等待；`26%→5%` 不能直接换算成节省了 21% 的总时间。

限 64 版的关系更集中：PTX 计算保持，SASS 新增 local 读写，local 动态计数大量增加；尽管实际驻留更高，就绪 warp 却从 0.16 降为 0.08，long scoreboard 升到约 60%，发射周期占比接近减半。释放寄存器带来的并行机会，被新增依赖和访存工作抵消了。聚合计数把问题定位到了这条路径；若要继续区分哪次恢复最拖慢 MMA，需要增加指令位置的采样。

barrier 比例此时还下降了。这符合“更多活跃周期耗在另一种等待”的情况，不能用这个百分比下降宣称同步已经优化。全部指标、精确名称与八份原始 CSV 见[counters.json](../../../../../examples/triton/results/gemm_pipeline/device/counters.json)。

### 6.6 用独立计时检验整体收益

计时在 profiler 退出后进行。输入和输出反复使用，每次实验先交替预热四组配置 0.5 秒，再做七轮轮换顺序的测量。CUDA events 包住一次 CUDA Graph 重放，以图内 launch 数相除，得到每次 GEMM 的平均设备时间；编译、图捕获和数据分配在计时之外。

先用每图 32 次 launch 做两次实验。出现较大的单轮波动后，又用 256 次加长窗口复测两次，保留全部 112 个样本。以下均为各次七轮的中位数，单位 μs：

| 配置 | 32 次/图，第 1 次 | 32 次/图，第 2 次 | 256 次/图，第 1 次 | 256 次/图，第 2 次 |
|---|---:|---:|---:|---:|
| 小块单阶段 | 55.552 | 55.840 | 67.568 | 65.284 |
| 小块三阶段 | 54.752 | 55.776 | 64.104 | 61.900 |
| 大块三阶段 | 62.240 | 62.240 | 58.680 | 63.096 |
| 大块限 64 | 432.192 | 430.464 | 470.032 | 443.360 |

限制寄存器的代价在四次实验中都很明显：相对同形状默认版慢约 6.9–8.0 倍。数值保持，资源、SASS、动态访问和等待变化一致，因而可以把这个退化连回寄存器分配。最高 occupancy 并非目标，**以可承受的状态成本持续供给计算**才是调配置时要争取的结果。

前三组的差距需要更谨慎地使用。小块三阶段的中位数在本轮略低于单阶段；大块与小块三阶段的先后顺序随窗口和轮次发生变化。历史[六轮记录](../../../../../examples/triton/results/gemm_pipeline/report.json)曾得到 59.98、56.29、52.79、421.47 μs，能够复现严重 spill 的代价，但前三组的小幅排序没有在这些不同测量中稳定保持。笔记本频率、桌面负载和测量窗口会影响结果；本轮记录了状态和所有样本，尚未逐项隔离其贡献。

因此，可以用现有证据排除这个形状下的 `maxnreg=64` 候选；在前三组中选生产配置，则应按实际调用方式、形状分布和设备运行条件继续测量。扩大 tile 的复用收益、流水的供数改善都需要扣除状态与执行成本；换一份更大矩阵、缩短 K 或改变输入复用条件，也会改变这笔账。

[32 次/图第一次](../../../../../examples/triton/results/gemm_pipeline/device/measure.json) · [第二次](../../../../../examples/triton/results/gemm_pipeline/device/measure-repeat.json) · [256 次/图第一次](../../../../../examples/triton/results/gemm_pipeline/device/measure-long.json) · [第二次](../../../../../examples/triton/results/gemm_pipeline/device/measure-long-repeat.json)

## 7. 实验与局部修改

从[实验中心](../../../../../examples/labs/index.md#gemm)下载实验包，进入 `examples/triton/gemm_pipeline`。先用 `python3 compare.py` 定位两份 TTGIR 中的异步搬运。重新编译、重放中间变换与运行设备各需要什么，见[实验手册](../../../../../examples/triton/gemm_pipeline/README.md)。若已有匹配的 GPU 环境，可以运行数值检查和计时。

```bash
python3 observe.py --check --bench --out ../runs/gemm-checked
```

五个配置各覆盖六种形状、两个随机种子，共 60 组矩阵；四个性能配置另检查完整测量形状。输入选用小整数 FP16，与 FP64 参考精确比较，同时核对输出保护区。

1. 比较 `expanded.mlir` 与 `prefetched.mlir`：找出两条 K=16 的 dot，标记第二条的累加输入，再找到第一条使用的跨轮片段。
2. 在后处理分支中改成 `acc + 2 * bias_value[None, :]` 后做 ReLU，同步修改数值参考。只运行 `--configs tile32x64_epilogue --check`，用 `--out` 保存到新的 `runs/` 目录；检查 bias 广播、乘加和 store 是否仍在同一 kernel。
3. 根据 `M=33、N=65、K=33` 推演 program `(1,1)` 的有效输出与两次 K 块，再对照 tail 产物中的 mask 和读取路径。

资源与性能对照使用[device_study.py](../../../../../examples/triton/gemm_pipeline/device_study.py)，计数使用独立的[collect_counters.py](../../../../../examples/triton/gemm_pipeline/collect_counters.py)。两者默认写入 `examples/triton/runs/gemm-device/`；完整命令见实验 README。做完前面的编译链观察后，可以选择下面这项局部修改：

4. 在 `observe.py` 的 `CONFIGS` 中，把最后一个纯 GEMM 配置命名为 `tile64x128_cap96`，将上限改为 96；保持 BM、BN、阶段数和输入不变。用新的 `--output` 目录编译并核对数值，再检查 PTX、local 空间和驻留上限。若继续测量，将该配置与默认大块版交替运行；先预测它会减少哪类成本、是否跨过新的驻留门槛，再比较 SASS、local sector、就绪 warp 与耗时。

## 8. 范围与后续

这里贯通的是行主序 FP16 GEMM、MMA v2 和 Ada 搬运路径。grouped ordering、persistent 工作分配与 split-K 分别在[工作分配](../scheduling/work_distribution.md)及[跨块存储](../memory/global_scratch.md)中继续展开；Hopper/Blackwell 的异步矩阵资源另见目标架构章节。

计时用于比较固定设备、形状和编译配置；笔记本功耗、频率、形状及输入复用条件改变后需要重新测量。本例保持有限小整数输入，浮点精度边界见[混合精度](../semantics/mixed_precision.md)。
