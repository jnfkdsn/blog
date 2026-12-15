---
order: 30
title: 矩阵指令选择与操作数准备
---

# 矩阵指令选择与操作数准备

`tt.dot` 给出一块矩阵乘加的数学关系。要在 GPU 上执行，编译器还要选定矩阵指令族、把输出分给各个 warp，再把 A、B 元素送到指令要求的线程局部槽。**矩阵 lowering 的主线就是把这几项选择逐步落实到 IR 和指令操作数。**

[矩阵片段](../layouts/matrix_fragments.md)已经给出了 MMA v2 的线程分工，[混合精度](../semantics/mixed_precision.md)解释了乘法模式。这一篇以 FP16 输入、FP32 累加的 `32×32×32` 矩阵乘为主例，追踪 Triton 3.8.0 在 `sm_89` 上如何自动生成这些片段，以及 shared、`ldmatrix` 和 MMA 怎样接起来。

## 1. 从块矩阵到目标指令

### 1.1 编译过程中的三个决定

| 阶段 | 已知信息与决定 | 产生的表示 |
|---|---|---|
| `AccelerateMatmul` | 目标、类型、精度、块形状、warp 数 → 选择 MMA 版本与输出分工 | MMA 结果布局、A/B 的 dot operand 布局、周围的布局转换 |
| 布局清理与操作数准备 | 输入当前持有者、矩阵指令所需持有者 → 选择搬运方式 | 保留的寄存器布局转换，或 `local_alloc/local_load` 与 shared 布局 |
| NVIDIA LLVM lowering | shared 地址映射、指令片段、每 warp 重复次数 → 展开访问和乘加 | NVVM `ldmatrix`、MMA inline assembly、输出转换与 store |

布局传播会尽量让邻接计算采用兼容分工，减少边界转换。遇到需要 shared 的 dot 输入，`ReduceDataDuplication` 可以把这段通信显式写成共享存储与加载；有转置、reshape 的输入，`OptimizeDotOperands` 还会尝试调整准备方式。随后 shared 分配与同步分析补齐地址和访问顺序。

### 1.2 选择矩阵指令是在解哪些约束

矩阵 lowering 可以分成“合法候选”和“候选代价”两步。合法性要求输入类型与精度模式受到支持、累加顺序符合程序允许的数值契约、参与线程按指令规则协作、每个片段槽取得正确坐标。形状较大时重复指令，形状不足时填充无效输入并限制写回；这两种扩展都要保持有效输出的数学含义。

合法方案通常有多种。选普通 FMA 可以使用灵活的局部表示；选矩阵指令能提高块乘加吞吐，却要支付片段准备、shared 通信和局部累加器的成本。同一指令族内，warp 怎样切分 M/N，又会改变输入副本与每 warp 的状态量。编译器需要连同“准备 A/B → 乘加 → 输出整理”整条链计算代价。

Triton 把这些决定拆到多个 Pass：先用目标与类型筛选指令族，用形状启发式安排 warp，再用布局传播和搬运 lowering 实现接口。这让通用变换能够继续清理后处理和转换，也意味着初始选择只是局部估计。下面分别检查这几层约束怎样落实。

### 1.3 主例的计算与阶段产物

主例 A、B 按行存储，一个 program 处理整个 `32×32` 输出，归约块 K=32。下面是完整主例计算体，与实验的 `main` 配置一致：

```python
@triton.jit
def matmul(a, b, c, m, n, k):
    i = tl.arange(0, 32)
    j = tl.arange(0, 32)
    r = tl.arange(0, 32)
    av = tl.load(a + i[:, None] * 32 + r[None, :],
                 (i[:, None] < m) & (r[None, :] < k), other=0)
    bv = tl.load(b + r[:, None] * 32 + j[None, :],
                 (r[:, None] < k) & (j[None, :] < n), other=0)
    value = tl.dot(av, bv, input_precision='ieee', out_dtype=tl.float32)
    tl.store(c + i[:, None] * 32 + j[None, :], value,
             (i[:, None] < m) & (j[None, :] < n))
```

运行时 m、n、k 表示这一块内的有效范围，分别不超过 32。掩码把无效归约项填为 0，输出仅写有效位置。编译配置为四个 warp。

[观察脚本](../../../../../examples/triton/matrix_lowering/observe.py)保留以下检查点。前三份沿后端前缀依次运行真实 Pass；`ttgir.mlir` 来自完整后端，含其间的其他清理和指令重排：

| 文件 | 此处观察什么 |
|---|---|
| [before.mlir](../../../../../examples/triton/results/matrix_lowering/main/before.mlir) | 矩阵加速前，dot 的结果采用 Blocked 分工 |
| [mma.mlir](../../../../../examples/triton/results/matrix_lowering/main/mma.mlir) | 矩阵加速刚写入的 MMA 与 dot operand 布局 |
| [shared.mlir](../../../../../examples/triton/results/matrix_lowering/main/shared.mlir) | 清理布局、准备 dot 操作数后，A/B 转换显式经过 shared |
| [ttgir.mlir](../../../../../examples/triton/results/matrix_lowering/main/ttgir.mlir) | 完整 TTGIR pipeline 的最终结果 |
| [allocated.mlir](../../../../../examples/triton/results/matrix_lowering/main/allocated.mlir) | A/B 和输出通信临时区的 shared 偏移 |
| [lowered.mlir](../../../../../examples/triton/results/matrix_lowering/main/lowered.mlir)、[kernel.ptx](../../../../../examples/triton/results/matrix_lowering/main/kernel.ptx) | 目标加载、局部打包、MMA 和最终写回 |

## 2. AccelerateMatmul 选择指令族与分工

### 2.1 目标能力与数值契约

`getMMAVersionSafe` 先根据计算能力列候选，再调用 `supportMMA` 检查当前 dot。`sm_89` 的候选是 MMA v2；FP16 输入可以采用这条路径。FP32 的完整精度 dot 则受到下面的判断约束：

```cpp
  if (aElemTy.isF32() && bElemTy.isF32() &&
      op.getInputPrecision() != InputPrecision::TF32)
    return false;
```

这也说明 [F32DotTC](../semantics/mixed_precision.md) 为什么排在矩阵加速前：它先把 `tf32x3` 或 `bf16x3/x6` 展开成目标可支持的 dot，再让 `AccelerateMatmul` 分别选择布局。`ieee` FP32 主例保持普通 FMA 路径。[支持条件源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1165)

### 2.2 四个 warp 怎样分担输出

对于没有串接其他 dot 的二维 MMA v2，`getMmaV2WarpsPerCTA` 从指令 M/N tile `16×8` 出发，估计两个方向要重复多少次。它每次把 warp 数加到剩余重复次数更多的方向，相同时优先 M：

```cpp
  SmallVector<int64_t> reps = {ceil(shape[0], int64_t{16}),
                               ceil(shape[1], int64_t{8})};
  SmallVector<unsigned> warps = {1, 1};
  // Balance repetitions to reduce register pressure, breaking ties toward M
  // because the lhs instruction tile uses more registers than the rhs.
  while (product(warps) < numWarps) {
    if (reps[0] >= reps[1]) {
      warps[0] *= 2;
      if (reps[0] != 1)
        reps[0] /= 2;
    } else {
      warps[1] *= 2;
      reps[1] /= 2;
    }
  }
```

对主例，初始重复数为 `[32/16,32/8]=[2,4]`：

| 步骤 | warp 划分 | 剩余 M/N 重复数 |
|---|---|---|
| 初始 | `[1,1]` | `[2,4]` |
| N 重复更多，分给 N | `[1,2]` | `[2,2]` |
| 相同，分给 M | `[2,2]` | `[1,2]` |

这样每个 warp 负责 16 行、共 16 列的输出，即两个 `16×8` 指令 tile；K=32 再分成两段 K=16。每个 warp 共执行 `1×2×2=4` 次 MMA。这个启发式试图平衡各方向重复工作和局部状态。[分工实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/Dialect.cpp#L481)

同一 `32×32×32` 块也可以用 `[1,4]`：每 warp 负责 `32×8` 输出，仍有四次 MMA，但 A 要在四个 N 分区间复用，B 的列则由各 warp 独占。`[2,2]` 时 A/B 各有两份 warp 副本。若按每 warp 所需的不同逻辑输入计数，两种方案分别为 `512+512` 与 `1024+256` 个 FP16；输出都是 256 个 FP32。真实准备成本还取决于局部参数能否复用、shared 访问方式与寄存器区间。

这就是平衡重复次数的意义：尽量避免某一操作数在大量 warp 间重复，同时控制单 warp 的片段。它没有完整预测 bank 冲突、后处理布局或后续调度。这里调整的是输出 M/N 分区；让多个执行组分别计算 K 的部分和还要增加合并步骤，属于另一项算法选择。

### 2.3 决定怎样写入 IR

变换前的 dot 是：

```mlir
    %32 = tt.dot %30, %31, %cst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf32, #blocked>
```

其 `#blocked` 是一般分布式布局。`AccelerateMatmul` 创建的新结果编码为：

```mlir
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
```

随后把累加器和 A/B 转成这套分工，重建 dot，再把结果转换回原来消费者所需的类型。刚执行完 Pass 的实际片段为：

```mlir
    %32 = ttg.convert_layout %cst : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #mma>
    %33 = ttg.convert_layout %30 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %34 = ttg.convert_layout %31 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %35 = tt.dot %33, %34, %32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %36 = ttg.convert_layout %35 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
```

`%32` 转换原累加器，`%33/%34` 为两路输入建立 dot operand 编码，`%35` 执行新 dot，`%36` 连接原消费者。此时转换还比较多，紧随其后的布局清理会合并可消除的往返。

[BlockedToMMA](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L490)对 MMA v2 的核心重建是：

```cpp
      int minBitwidth =
          std::min(computeOrigBitWidth(a), computeOrigBitWidth(b));
      a = convertDotOperandForMMA(a, 0, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      b = convertDotOperandForMMA(b, 1, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      newDot = DotOp::create(rewriter, dotOp.getLoc(), mmaResult.newRetType, a,
                             b, mmaResult.newAcc, dotOp.getInputPrecision(),
                             dotOp.getMaxNumImpreciseAcc());
```

`convertDotOperandForMMA` 取得同一个结果父布局，并用 `opIdx=0/1` 区分 A/B。FP16 的 `kWidth=2` 对应局部成对元素的打包需求。

## 3. 把输入送到矩阵指令要求的位置

### 3.1 为什么要经过 shared

全局读取倾向于让相邻 lane 取得连续地址；矩阵指令要求每个 lane 持有特定行列片段。两套分工之间常常需要跨线程传值。对主例，dot operand 中 A 会跨 N 方向 warp 复用，B 会跨 M 方向 warp 复用，shared 为各消费线程提供共同的数据来源。

`ReduceDataDuplication` 遍历布局转换，先检查目标是否为 dot operand，以及该转换是否需要 shared：

```cpp
      auto dstDotOp =
          dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
      if (!dstDotOp)
        return;
      if (!cvtNeedsSharedMemory(srcType, dstType))
        return;
```

条件成立后，它根据源形状、访存方向、目标 dot operand 和元素类型选择 swizzled shared 布局，创建 `LocalAllocOp` 与 `LocalLoadOp`，替换原转换。原本隐含在 `convert_layout` 中的中转因此成为可分析、可分配的 shared 对象。[完整实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/ReduceDataDuplication.cpp#L34)

主例对应的真实 IR 是：

```mlir
    %30 = ttg.local_alloc %17 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %31 = ttg.local_load %30 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %32 = ttg.local_alloc %29 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
    %33 = ttg.local_load %32 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %34 = tt.dot %31, %33, %cst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
```

两个 `local_alloc` 分别把 A/B 的分布式寄存器值写入 shared；两个 `local_load` 按各自 dot operand 布局取出。虽然共用一份 `#shared` 定义，它们仍是两个独立分配。

### 3.2 布局、容量和生命周期

主例 shared 编码为：

```mlir
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
```

它沿最后一维连续，以 8 个 FP16 为一组，在行方向每 2 行改变相位，最多 4 个相位。对这份 `[32,32]` 编码，元素偏移可写为：

```text
phase = floor(row / 2) mod 4
physical_col = (floor(col / 8) xor phase) * 8 + col mod 8
offset = row * 32 + physical_col
```

[Shared 布局](../layouts/shared.md)解释了这种 swizzle 如何改变 bank 对应关系。降低 local load 时，编译器把 shared 地址映射与目标寄存器映射组合起来，才能决定哪些线程提供地址、值返回哪些槽。

两块 FP16 矩阵各占 `32×32×2=2048` 字节；分配结果为 A 偏移 0、B 偏移 2048。结果从 MMA 转回输出布局也需要 shared 临时区，FP32 的 `32×32` 结果占 4096 字节。由于这时 A/B 已读完，结果转换复用偏移 0 的空间，模块总需求为 4096 字节。同步分析在复用边界保证旧读取完成，之后才写新值。

## 4. local_load 怎样成为 ldmatrix

### 4.1 匹配地址与片段关系

NVIDIA 的 `LocalLoadOpConversion` 先取得目标寄存器布局和 shared 描述符。在 `lowerLdStMatrix` 中，两个布局组合为 `cvt`，表达目标 `(register,lane,warp)` 需要访问的 shared 位置：

```cpp
  auto memLayout = toLinearLayout(memDescType);
  auto cvt = regLayout.invertAndCompose(memLayout);
```

随后尝试普通和转置两种指令形式。目标能力、元素位宽、跨 CTA 情况以及布局能否拆出指令 tile 都参与判断。关键一步是寻找允许拆分 tile 的寄存器置换：

```cpp
  ColumnAction permDivide;
  if (auto maybePermutation = regPermForDivide(cvt, tile, /*left=*/true)) {
    permDivide = maybePermutation.value();
  } else {
    return failure();
  }
```

把这个判断写成 Linear Layout 的分解会更清楚。设 F 为 `cvt`，T 为一条指令要求的连续子 tile，P 为允许的寄存器基位排列。编译器寻找余下布局 Q，使得：

```text
P(F) = T * Q
```

这里 `*` 是 Linear Layout 的布局乘积：T 描述指令内部低位怎样移动，Q 描述重复这项移动时高位怎样改变。`regPermForDivide` 先尝试把合适的 register 基向量排到前面，随后实际执行 `divideLeft(cvt, tile)` 检查分解是否成立。元素总数相同只是容量条件；基向量若仍把这些低位与其他输出方向耦合，就无法抽出 T。

分解成功后，源码使用 `zerosLike(tile) * Q` 构造重复位置：指令内部的连续偏移由硬件承担，编译器计算每次重复的行地址、warp 偏移和 shared 基址。转置形式还要排列 lane 基位，并在返回值中恢复原寄存器顺序。此前发生的槽位重排因此不会改变消费者所见的逻辑坐标。

这个过程把“目标加载布局是否适合 `ldmatrix`”化为布局分解问题，再创建 `NVVM::LdMatrixOp`；匹配失败则由其他转换实现这次 local load。[地址映射入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/MemoryOpToLLVM.cpp#L75) · [指令 tile 匹配与 divideLeft](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Utility.cpp#L194)

### 4.2 一次协作加载返回什么

主例 A 的一条实际 PTX 为：

```ptx
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r17, %r18, %r19, %r20}, [%r86];
```

`m8n8.x4` 表示一个 warp 协作加载四块 `8×8` 的 16 位元素：共 256 个元素，每 lane 得到 8 个 FP16，打包为四个 32 位寄存器。不同 lane 提供对应矩阵行的地址，指令按固定规则把片段分给线程。主例 A 每 lane 共需 16 个 FP16，因此执行两条这样的加载。

B 使用转置形式：

```ptx
ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r21, %r22, %r33, %r34}, [%r95+2048];
```

`+2048` 对应 B 的 shared 分配偏移。`.trans` 使 shared 中的元素按转置读取规则进入目标寄存器位置，准备 MMA 的 B 片段；这一步仍保留逻辑乘法 `A×B`。[PTX ldmatrix 契约](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix)

对应的 LLVM dialect 已经明确标出了返回的四个 i32：

```mlir
    %1182 = nvvm.ldmatrix %1181 {eltType = #nvvm.ld_st_matrix_elt_type<b16>, layout = #nvvm.mma_layout<row>, num = 4 : i32, shape = #nvvm.ld_st_matrix_shape<m = 8, n = 8>} : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
```

这四个 i32 保存 FP16 位模式。之后 MMA 操作数打包会按 dot operand 的局部槽取值，组合成矩阵指令接受的参数。

## 5. MMA 展开与后处理

### 5.1 从片段槽到四次乘加

`DotOpConversion` 读取已经选好的结果编码：MMA v2 进入 `convertMMA`，Blocked 进入普通 FMA dot。实现选择在上游已经写入 IR，LLVM lowering 在这里展开该选择。

`getValuesFromDotOperandLayoutStruct` 根据元素位宽打包局部值。FP16 每两项装进一个 i32，保持其位表示；四个 A 参数共承载 8 个 FP16，两个 B 参数共承载 4 个 FP16。结果参数则是四个独立的 FP32 累加器。[MMAv2 打包](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAv2.cpp#L85)

主例第一条 MMA 实际使用前面加载的寄存器：

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 { %r25, %r26, %r27, %r28 }, { %r17, %r18, %r19, %r20 }, { %r21, %r22 }, { %r25, %r26, %r27, %r28 };
```

四条 MMA 的操作数组合如下，表中只缩写寄存器编号，顺序来自实际 PTX：

| 调用 | A 的四个 i32 | B 的两个 i32 | 更新的 FP32 累加器 |
|---|---|---|---|
| 1 | 17–20 | 21、22 | 25–28 |
| 2 | 17–20 | 23、24 | 35–38 |
| 3 | 29–32 | 33、34 | 25–28 |
| 4 | 29–32 | 39、40 | 35–38 |

前两次复用同一份 A，计算两个 N tile 的首段 K；后两次用下一份 A/B 更新同样两组累加器。每 lane 最终持有 8 个 FP32 输出，128 个线程合计 1024 个元素。

这种重复来自源码里的 K/M/N 循环：

```cpp
  for (int b = 0; b < repBatch; ++b)
    for (int k = 0; k < repK; ++k)
      for (int m = 0; m < repM; ++m)
        for (int n = 0; n < repN; ++n) {
          callMma(b, m, n, k);
        }
```

它们是编译器生成指令时执行的 C++ 循环，最终主例 PTX 中出现四条静态 MMA。

### 5.2 后处理接在局部累加值上

加入 `relu(2*C + bias[j])` 后，最终 TTGIR 让后处理继续使用 MMA 结果分工：

```mlir
    %41 = arith.mulf %35, %cst_3 : tensor<32x32xf32, #mma>
    %42 = tt.expand_dims %40 {axis = 0 : i32} : tensor<32xf32, #ttg.slice<{dim = 0, parent = #mma}>> -> tensor<1x32xf32, #mma>
    %43 = tt.broadcast %42 : tensor<1x32xf32, #mma> -> tensor<32x32xf32, #mma>
    %44 = arith.addf %41, %43 : tensor<32x32xf32, #mma>
    %45 = arith.maxnumf %44, %cst_2 : tensor<32x32xf32, #mma>
```

`%35` 是矩阵乘结果，`%cst_3` 是 2；bias 按输出列加载，再广播到行。乘、加和 max 都在 `#mma` 布局下执行，最后才转换为输出布局。生成的 kernel 无需为原始 C 单独写一份全局中间矩阵。

结果布局转换仍可能经过 shared。编译器消去的是矩阵乘与后处理之间的全局写回/再读取，同时保留输出分工需要的线程通信。更复杂的归约后处理还要重新评估通信和寄存器成本。

## 6. 改变输入条件后的观察与练习

### 6.1 输出变宽与精度变化

主例及对照保留同一个计算结构，编译结果如下：

| 配置 | warp 划分 | 每 warp 静态 MMA 数 | 模块 shared |
|---|---|---:|---:|
| `32×32×32` FP16 | `[2,2]` | 4 | 4096 B |
| `32×64×32` FP16 | `[1,4]` | 8 | 8192 B |
| `32×32×32` FP16 加后处理 | `[2,2]` | 4 | 4096 B |
| `32×32×32` FP32 `ieee` | Blocked 路径 | 0，使用标量 FMA | 8192 B |

N 增至 64 后，初始 M/N 重复数为 `[2,8]`，四个 warp 都分到 N 方向。每 warp 要处理更多 M tile，累加结果也从每 lane 8 个增至 16 个。shared 需求由输入准备和输出转换的生命周期共同决定。

另一个对照将 B 物理保存为 `[N,K]`，加载后用 `tl.trans` 提供 `[K,N]`。最终 IR 保留一般布局转换与 transpose 来准备 B，A 仍走显式 local load；PTX 因而只有 A 的两条 `ldmatrix`。一般布局转换本身也可能使用 shared，应同时检查它的 lowering 与总分配。[转置存储结果](../../../../../examples/triton/results/matrix_lowering/transposed/ttgir.mlir)

### 6.2 局部任务

按[实验入口](../../../../../examples/triton/matrix_lowering/README.md)生成产物，先看阶段差异，再核对数值。正文[参考报告](../../../../../examples/triton/results/matrix_lowering/report.json)包含五种配置，每种检查满块、非整块尾部、单元素、K=0 和空输出。

1. 把 `num_warps` 从 4 改成 2。按 `getMmaV2WarpsPerCTA` 推导主例的分工，再预测每 warp 的 MMA 次数和每 lane 的输出数量。运行 `--num-warps 2`，核对 `mma.mlir` 与 PTX。
2. 对比 `main` 和 `epilogue`，找到原始矩阵乘结果到最终 store 的所有使用。确认缩放、bias、ReLU 在哪种布局下计算；指出最后一次 shared 通信服务于哪项转换。

本篇数值验证使用小整数输入，便于与 FP64 参考逐元素精确比较；一般浮点误差按混合精度篇的方法另行检查。输入分块循环、异步搬运和流水化在后续调度篇展开，Hopper/Blackwell 的矩阵存储协议由架构篇分别说明。
