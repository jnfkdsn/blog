---
order: 70
title: 矩阵计算的混合精度与缩放
---

# 矩阵计算的混合精度与缩放

矩阵乘常用较窄的输入提高吞吐、减少搬运，再用较宽的累加器保存部分和。编译器还可以把一次 FP32 矩阵乘拆成几次低精度矩阵乘，在速度和误差之间提供更多选择。要判断这些变换，需要沿数据经过的位置分别看精度：**输入保存了什么、乘法用了什么、部分和怎样累加、最终怎样写回。**

[矩阵片段](../layouts/matrix_fragments.md)解释了元素交给哪个线程，这一篇解释这些元素以什么数值参与计算。先比较同一程序的精度选择，再追踪 `F32DotTC` 怎样把一种选择改写成多次 dot，最后加入按 K 分组的缩放。实验使用 Triton 3.8.0、RTX 4060 Laptop（`sm_89`）。

## 1. 一次矩阵乘中的四处精度选择

设原始输入为 A、B，输出为 `C[i,j] = Σk A[i,k] B[k,j]`。数据依次经过：

```text
原始 A、B
   │ 转为输入存储格式：FP32 / FP16 / BF16 / FP8
   ↓
加载输入
   │ 乘法模式：FP32、TF32，或若干次低精度乘法
   ↓
乘积与部分和
   │ 累加类型、累加顺序、分段合并
   ↓
最终结果
   │ 转为输出存储格式
   ↓
写回 C
```

这四处改变会留下不同的误差。把 `1 + 2^-12` 存成 FP16 时，它会舍入为 1；之后即使用 FP32 累加，参与乘法的输入也已经是 1。保留 FP32 输入、选择 TF32，则这部分信息在乘法路径中丢失。最后把 FP32 结果存回 FP16，还会发生一次输出舍入。

下面是配套实验的完整计算体。三个指针的元素类型由编译配置指定，矩阵固定为 `16×32` 乘 `32×16`，`PREC` 选择乘法模式：

```python
@triton.jit
def dot(a, b, c, PREC: tl.constexpr):
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    k = tl.arange(0, 32)
    av = tl.load(a + i[:, None] * 32 + k[None, :])
    bv = tl.load(b + k[:, None] * 16 + j[None, :])
    out = tl.dot(av, bv, input_precision=PREC, out_dtype=tl.float32)
    tl.store(c + i[:, None] * 16 + j[None, :], out)
```

`out_dtype` 规定 dot 结果和累加器的类型。若 `c` 指向 FP16，最后的 store 会先把这个 FP32 结果转为 FP16。`input_precision` 则用于 FP32×FP32 的乘法实现选择；FP16、BF16、FP8 输入有各自的矩阵指令路径。[语言接口](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)

## 2. 同一份输入，误差出现在哪一步

### 2.1 小残差与相消

取 `δ = 2^-12 = 0.000244140625`，构造两组输入：

- **单位阵对照**：A 的前 16 列为 `(1+δ)I`，B 的前 16 行为 I，其余为 0；输出对角线应为 `1+δ`。
- **相消对照**：A 每行前两个元素为 `[1+δ, -1]`，B 前两行为 1，其余为 0；每个输出应为 δ。

两组程序和形状完全相同，只改变输入值。实际 GPU 结果如下：

| 输入存储 / 乘法模式 / 输出存储 | 单位阵对角线 | 相消结果 |
|---|---:|---:|
| FP32 / `ieee` / FP32 | 1.000244140625 | 0.000244140625 |
| FP32 / `tf32` / FP32 | 1 | 0 |
| FP32 / `tf32x3` / FP32 | 1.000244140625 | 0.000244140625 |
| FP32 / `bf16x3` 或 `bf16x6` / FP32 | 1.000244140625 | 0.000244140625 |
| FP16、BF16 或 FP8 E4M3 / 对应矩阵路径 / FP32 | 1 | 0 |
| FP32 / `ieee` / FP16 | 1 | 0.000244140625 |

最后一行尤其有用：FP16 在 1 附近装不下这个增量，但可以精确表示单独的 `2^-12`。因此，同样写回 FP16，单位阵对照丢掉增量，相消对照却保留结果。误差取决于舍入位置和当时的数值大小。

### 2.2 两个参考值把输入量化与计算误差分开

随机输入的比较要保留两个参考：

```text
原始参考 = 原始 FP32 输入转 FP64后相乘
存储参考 = 已量化的输入转 FP64后相乘
```

前者衡量从原始数据到输出的整体变化，后者观察输入已经固定之后的计算变化。固定种子 29 的 `16×32×16` 实测最大绝对误差为：

| 实现 | 相对原始参考 | 相对存储参考 |
|---|---:|---:|
| FP32 `ieee` | 2.39e-6 | 2.39e-6 |
| FP32 `tf32` | 1.39e-2 | 1.39e-2 |
| FP32 `tf32x3` | 4.10e-6 | 4.10e-6 |
| FP32 `bf16x3` | 1.04e-4 | 1.04e-4 |
| FP32 `bf16x6` | 2.19e-6 | 2.19e-6 |
| FP16 输入、FP32 累加/输出 | 7.42e-3 | 2.26e-6 |
| FP8 E4M3 输入、FP32 累加/输出 | 7.15e-1 | 1.40e-3 |

FP16 一行的大部分差异来自输入量化。FP8 一行还显示，量化后的输入交给 FP8 矩阵指令，与 FP64 点积仍有差异。PTX 对 FP8 乘法精度和 FP32 累加分别规定，并将具体累加顺序等细节留给实现；从 `.f32.e4m3.e4m3.f32` 可以读出各操作数类型，无法据此推导所有内部舍入步骤。[MMA 数值契约](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

## 3. F32DotTC：用多次低精度 dot 保存残差

### 3.1 分解的原理与成本

把 a 拆为低精度可表示的主项 `ah` 和剩余部分 `al`，b 同理：

$$
a = a_h + a_l,\quad b = b_h + b_l,
$$

$$
ab = a_hb_h + a_lb_h + a_hb_l + a_lb_l.
$$

只保留主项乘积会丢掉两项一阶误差；再计算 `al*bh` 和 `ah*bl`，通常就能保留主要残差信息。最后的 `al*bl` 量级更小，可以作为近似中的舍弃项。矩阵版本将标量乘法换成 dot，使用 FP32 部分和合并。

代价也很具体：输入要做转换和减法，原来一次 dot 变成三次，主项和残差占用更多局部槽。它能否划算取决于目标低精度矩阵吞吐、额外转换和寄存器成本，以及应用允许的误差。

### 3.2 TF32x3 的真实改写

`F32DotTC` 位于 TTGIR 转换之后、矩阵加速选择之前。Pattern 先确认输入是 FP32，且模式为 `tf32x3`：

```cpp
    if (!(dotOp.getInputPrecision() == InputPrecision::TF32x3 &&
          isF32(dotOp.getA()) && isF32(dotOp.getB()))) {
      return failure();
    }
```

[固定源码中的 TF32x3](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/F32DotTC.cpp#L143)随后用 `cvt.rna.tf32.f32` 得到主项，再以 FP32 减法求残差。这个转换采用 nearest、ties-away 舍入，主项仍以 f32 类型承载，但其有效精度已经缩到 TF32。

[Pass 后的真实 IR](../../../../../examples/triton/results/mixed_precision/tf32x3/after.mlir)中，`%30/%31` 是 A/B，`%32` 是原累加器，`%cst_0` 是零矩阵：

```mlir
    %33 = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %30 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> -> tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %34 = arith.subf %30, %33 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %35 = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %31 : tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    %36 = arith.subf %31, %35 : tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>>
    %37 = tt.dot %34, %35, %cst_0, inputPrecision = tf32 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<16x16xf32, #blocked1>
    %38 = tt.dot %33, %36, %37, inputPrecision = tf32 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<16x16xf32, #blocked1>
    %39 = arith.cmpf uno, %38, %38 : tensor<16x16xf32, #blocked1>
    %40 = arith.select %39, %cst_0, %38 : tensor<16x16xi1, #blocked1>, tensor<16x16xf32, #blocked1>
    %41 = tt.dot %33, %35, %40, inputPrecision = tf32 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> * tensor<32x16xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked1}>> -> tensor<16x16xf32, #blocked1>
    %42 = arith.addf %41, %32 : tensor<16x16xf32, #blocked1>
```

这些定义形成一条完整的计算链：

| 值 | 计算含义 |
|---|---|
| `%33`、`%35` | A、B 的主项 |
| `%34`、`%36` | 原 FP32 输入减去主项，得到残差 |
| `%37` | A 残差 × B 主项 |
| `%38` | 再加 A 主项 × B 残差 |
| `%40` | 对交叉项中的 NaN 作特殊值处理 |
| `%41` | 加入主项 × 主项 |
| `%42` | 加回原 dot 的累加器 |

`%39/%40` 来自分解引入的特殊值问题。例如 `1×Inf` 的主项应产生 Inf，交叉项却可能引入 `0×Inf`，从而产生 NaN。实现先清理交叉项的 NaN，再计算主项；原始输入中的 NaN 仍可能通过主项传播。有限数的残差推导与这段特殊值处理共同构成实际实现。

### 3.3 BF16x3 与 BF16x6 如何选择项

BF16 的指数范围接近 FP32，有效尾数较短。`splitF32` 反复做三件事：转为 BF16、扩回 FP32、从剩余值中减去它。最后一次只保存 BF16 部分：

```cpp
  for (unsigned i = 0; i < N; ++i) {
    Value inputAsBF16 =
        convertValue<arith::TruncFOp>(input, rewriter.getBF16Type(), rewriter);
    if (i != N - 1) {
      Value inputAsF32 = convertValue<arith::ExtFOp>(
          inputAsBF16, rewriter.getF32Type(), rewriter);
      input =
          arith::SubFOp::create(rewriter, input.getLoc(), input, inputAsF32);
    }
    splitInputs.push_back(inputAsBF16);
  }
```

`bf16x3` 拆出主项和一份残差，计算 `mid×hi`、`hi×mid`、`hi×hi`。`bf16x6` 再拆出一份更小残差，另外保留 `mid×mid`、`lo×hi`、`hi×lo`。实现里的 switch 先生成这三项，再落入 `bf16x3` 的分支。

A 的第一次分解在真实 IR 中是：

```mlir
    %33 = arith.truncf %30 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> to tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %34 = arith.extf %33 : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> to tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %35 = arith.subf %30, %34 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
    %36 = arith.truncf %35 : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>> to tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked1}>>
```

`%33` 是 BF16 主项，`%35` 是用原 FP32 值减去扩回的主项，`%36` 才是 BF16 残差。这里 `arith.truncf` 表示转换到较窄浮点类型，具体舍入由该转换的实现确定。B 做同样分解，然后三次或六次 dot 串接部分和。[完整前后产物](../../../../../examples/triton/results/mixed_precision/bf16x3/after.mlir)

这些 dot 到达矩阵加速阶段后，还会选择 warp 分工、指令 tile 和重复次数。`x3` 表示三项矩阵计算；最终静态 PTX 条数还受 tile 和布局影响。

## 4. 从精度选择到实际指令

同一个 `tl.dot` 在 sm_89 上得到以下路径：

| 配置 | 主要计算指令 |
|---|---|
| FP32 `ieee` | 标量 `fma.rn.f32` |
| FP32 `tf32` / `tf32x3` | `mma.sync...f32.tf32.tf32.f32` |
| FP32 `bf16x3` / `bf16x6` | 分解后使用 `mma.sync...f32.bf16.bf16.f32` |
| FP16 输入 | `mma.sync...f32.f16.f16.f32` |
| FP8 E4M3 输入 | `mma.sync...f32.e4m3.e4m3.f32` |

例如 FP8 实验实际生成：

```ptx
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 { %r9, %r10, %r11, %r12 }, { %r13, %r14, %r15, %r16 }, { %r17, %r18 }, { %r9, %r10, %r11, %r12 };
```

[MMAv2 的 `getMmaTypeDot`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAv2.cpp#L389)根据输入与结果类型分支，在 FP32 路径中再读取 precision。编译器先遵守数值选择，再选择可实现它的指令；矩阵指令与操作数准备的完整过程见[下一篇](../codegen/matrix.md)。

## 5. 分组缩放：让低位宽表示适应局部范围

### 5.1 量化值与尺度共同表示输入

FP8 元素 q 配上尺度 s，表示近似值 `s*q`。较大尺度扩大这一组的可表示范围，也放大相邻量化值之间的间距；按较小组选择尺度能适应局部范围，但增加尺度存储和准备工作。

沿 K 每 32 个元素共用一个尺度时，矩阵乘为：

$$
C_{ij}=\sum_g s^A_{i,g}s^B_{j,g}
             \sum_{k=32g}^{32g+31}q^A_{ik}q^B_{kj}.
$$

`dot_scaled` 的 A 尺度形状为 `[M,K/32]`，B 尺度形状为 `[N,K/32]`。B 的第一维对应输出列 j，第二维才是 K 分组。

E8M0 尺度字节 e 在普通有效范围内表示 `2^(e-127)`，`0xFF` 用于 NaN。取 M=N=16、K=64，所有 q 都为 1：

| K 范围 | A 尺度字节 / 值 | B 尺度字节 / 值 | 对每个输出的贡献 |
|---|---|---|---:|
| 0–31 | 127 / 1 | 127 / 1 | 32 |
| 32–63 | 128 / 2 | 129 / 4 | 256 |

结果是 288。两组贡献分别乘自己的尺度后再合并，尺度不能从整个 K 求和中随意提出。

### 5.2 sm_89 怎样实现 scaled dot

本例的关键 DSL 为：

```python
ascale = tl.load(sa + i[:, None] * 2 + g[None, :])
bscale = tl.load(sb + j[:, None] * 2 + g[None, :])
out = tl.dot_scaled(av, ascale, 'e4m3', bv, bscale, 'e4m3')
```

Ada 上这份程序展开为“FP8 转 BF16 → 尺度转 BF16并广播 → 逐元素乘尺度 → BF16 dot”。`DecomposeScaledBlocked::getComputeType` 对本例选择 BF16；整数尺度先扩为 i16、左移 7 位，再 bitcast 成 BF16。127 左移 7 位是 `0x3f80`，恰好为 BF16 的 1。

[实际 TTGIR](../../../../../examples/triton/results/mixed_precision/scaled/ttgir.mlir)的 A 路径如下，`%18` 是 FP8 数据，`%45` 是尺度字节，`%cst_2` 的所有元素都是 7：

```mlir
    %53 = tt.fp_to_fp %18 : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %54 = arith.extui %45 : tensor<16x2xi8, #ttg.slice<{dim = 2, parent = #linear1}>> to tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %55 = arith.shli %54, %cst_2 : tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %56 = tt.bitcast %55 : tensor<16x2xi16, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<16x2xbf16, #ttg.slice<{dim = 2, parent = #linear1}>>
    %57 = tt.expand_dims %56 {axis = 2 : i32} : tensor<16x2xbf16, #ttg.slice<{dim = 2, parent = #linear1}>> -> tensor<16x2x1xbf16, #linear1>
    %58 = tt.broadcast %57 : tensor<16x2x1xbf16, #linear1> -> tensor<16x2x32xbf16, #linear1>
    %59 = tt.reshape %58 : tensor<16x2x32xbf16, #linear1> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %60 = arith.mulf %53, %59 : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
```

`%58` 将每个尺度广播为 32 份，`%59` 把 `[16,2,32]` 恢复为 `[16,64]`，所以 `%60` 的每个数据元素都乘上所属 K 组的尺度。B 还需转置尺度维度，以匹配 `[64,16]` 的数据。

源码接着处理尺度 NaN，构造普通 `DotOp`，最后恢复原结果布局。[分解实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.cpp#L27)把这些工作写得很直接：

```cpp
  auto scaledA = scaleArg(rewriter, scaledDotOp, 0, computeType);
  scaledA = cvtDotOperand(rewriter, scaledDotOp, 0, scaledA);
  auto scaledB = scaleArg(rewriter, scaledDotOp, 1, computeType);
  scaledB = cvtDotOperand(rewriter, scaledDotOp, 1, scaledB);
  auto newDot = DotOp::create(rewriter, scaledDotOp.getLoc(), scaledA, scaledB,
                              scaledDotOp.getC());

  rewriter.replaceOpWithNewOp<ConvertLayoutOp>(scaledDotOp,
                                               scaledDotOp.getType(), newDot);
```

主例得到 288；把两组尺度改为 A=`[2,1]`、B=`[0.5,2]` 后得到 96；再改变两组 q 的值，得到 704。三组均与独立 FP64 参考逐元素一致。支持原生块缩放矩阵指令的后端会采用另一条实现路径，尺度的逻辑对应关系仍需保持。

## 6. 累加策略与局部练习

长 K 归约还涉及部分和维护。在 Hopper 的特定 FP8→FP32 WGMMA 路径中，`max_num_imprecise_acc` 控制低精度内部累加分段：实现维护 `numLowPrecisionAcc`，达到阈值或最后一段时，把部分累加器合入外层结果，再清空部分状态。[WGMMA 源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/WGMMA.cpp#L330)

较短分段会增加合并工作，较长分段则让更多项经过该内部累加路径。这项选择与输入量化、最终写回分别发生在不同位置。Hopper 的设备数值验证随对应后端展开。

用[实验入口](../../../../../examples/triton/mixed_precision/README.md)运行[观察脚本](../../../../../examples/triton/mixed_precision/observe.py)，完整[参考结果](../../../../../examples/triton/results/mixed_precision/report.json)记录输入、模式、设备和两类误差。

1. 把 δ 从 `2^-12` 改为 `2^-8`。先预测 FP16、BF16、TF32 三条路径的单位阵与相消结果，再用 `--delta 0.00390625` 核对。解释“在 1 附近保留增量”和“保存独立小值”的差别。
2. 将 scaled dot 的第一组 qA 改为 2、qB 改为 3，第二组 qB 改为 2，尺度仍为 A=`[1,2]`、B=`[1,4]`。手算两组贡献，再核对脚本中的对应输入。沿 `%54–%60` 解释尺度如何到达这些元素。

数值表记录的是指定输入的实际误差，性能需要另外测量。此处设备验证覆盖 sm_89，FP4、原生 MX 指令和 Hopper 累加策略由后续架构篇继续展开。
