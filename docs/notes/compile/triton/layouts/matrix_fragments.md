---
order: 70
title: 矩阵操作数与累加器片段
---

# 矩阵操作数与累加器片段

普通逐元素加法可以让每个线程独立处理自己的输入。矩阵指令的执行单位则是一组线程：它们共同提供 A、B 和累加器，执行一块矩阵乘加，再按约定分走输出。**片段（fragment）就是这块逻辑矩阵分配给某个线程的那部分元素。**

编译器要完成两个连接：把加载得到的值送到矩阵指令要求的位置；把矩阵指令产生的片段送到下一项计算或最终存储。Triton 用矩阵结果布局和 dot 操作数布局描述这些位置，并通过布局转换准备数据。

这一篇先建立一条指令的片段关系，再扩展到多 warp 的 program。目标固定为 `sm_89` 上的 MMA v2，FP16 输入、FP32 累加；[数值精度](../semantics/mixed_precision.md)和[指令选择](../codegen/matrix.md)随后展开。

## 1. 逻辑矩阵与指令片段

### 1.1 矩阵指令定义了一份分布式操作数契约

一般的点乘可以让一个线程顺序读取一整行 A 和一整列 B，再累加出一个结果。warp 级矩阵指令采用另一种接口：多个线程一起提交输入片段，硬件执行块矩阵运算，再把输出交回各线程。一次指令能利用矩阵单元，但调用者必须按固定的槽位分布提供数据。

可以把三份输入布局写成映射：

```text
L_A: (lane, slot) → (m, k)
L_B: (lane, slot) → (k, n)
L_C: (lane, slot) → (m, n)
```

指令要求位置 p 中保存的分别是 `A[L_A(p)]`、`B[L_B(p)]` 和 `C[L_C(p)]`。执行之后，输出布局 `L_D` 决定哪一个位置接收哪个矩阵结果。这是判断片段准备是否正确的条件：**每个操作数槽必须拿到契约指定的逻辑元素，累加器也必须对应同一个输出坐标。**

编译器可以选择把哪些逻辑 tile 分给这个 warp，可以改变 shared 中的存放方式，也可以重排临时寄存器。到了 MMA 指令入口，这些选择都要转换成同一份接口。后面的 lane 5 表是在展开这份映射；硬件内部怎样布置乘法器和连线，需要另外的微架构资料，编译器以公开的指令契约为依据。[PTX 的矩阵片段定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float)

### 1.2 一条指令计算多大范围

`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 描述一个 warp 共同执行的矩阵乘加：

```text
D[16×8] = A[16×16] × B[16×8] + C[16×8]
```

其中 M=16、N=8 是输出范围，K=16 是本次指令累加的归约长度。32 个 lane 分担这三块矩阵：每个 lane 提供 8 个 A 元素、4 个 B 元素、4 个 C 元素，并接收 4 个 D 元素。这里 C 是输入累加器，D 是更新后的结果，二者采用相同位置分布。

指令中的 `row.col` 对应其 A/B 操作数约定。内存中的矩阵可以另有行列步长；编译器按实际地址加载后，再整理成指令所需片段。

### 1.3 program 可以覆盖多条指令

如果一个 program 计算 `32×32` 输出，并消费 K=32 的输入块，数学上需要：

```text
(32/16) × (32/8) × (32/16) = 16
```

份指令 tile 工作。这些工作可以由多个 warp 分担，一个 warp 也可以顺序执行多条 MMA。program 形状决定整个块算法，指令形状决定最小硬件乘加单元；warp 布局和局部槽将两者接起来。

### 1.4 供数布局怎样与指令片段接起来

完整路径涉及三种映射。global load 布局 P 把线程位置映到逻辑坐标，决定谁读取哪些输入；shared 布局 S 把存储偏移映到逻辑坐标，它的逆映射给出元素的存放位置；矩阵片段布局 F 则把指令槽位映到所需坐标。经 shared 中转时，生产者写入 `S⁻¹(P(p))`，消费者读取 `S⁻¹(F(q))`。两次映射指向同一个逻辑元素，值就能从加载线程到达矩阵操作数槽。

`ldmatrix` 提供一组固定的协作加载映射。编译器若能把 `S⁻¹∘F` 分解为它支持的小 tile 与若干重复，就可以用少量专用指令准备片段。swizzle 调整 S，使供数既满足片段分布，又尽量避免 shared bank 冲突；普通 shared load 和线程间重排则提供其他实现路线。因而 shared swizzle、`ldmatrix` 和 MMA 是三个相接的约束，分别控制存放、协作读取与乘加接口。

本篇先固定 F，学会读出元素归属；[矩阵 lowering](../codegen/matrix.md)再把 S 的选择和指令匹配接上。这样更换矩阵形状或指令族时，仍可沿这三种映射检查供数过程。

## 2. Triton 怎样表示 A、B 和累加器

### 2.1 父布局规定结果分布

配套实验用 Gluon 显式选择矩阵布局，先固定布局再观察 lowering。[单 warp 的真实 TTGIR](../../../../../examples/triton/results/matrix_fragments/instruction/input.mlir)包含：

```mlir
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
```

`versionMajor=2` 指定 MMA v2，`warpsPerCTA=[1,1]` 表示输出的 M/N 方向各由一个 warp 分区，`instrShape=[16,8]` 给出该编码中的基本 M/N tile。K 的指令粒度还要结合操作数类型和目标指令确定。

A 和 B 都引用这个父布局，分别带 `opIdx=0/1`：

```mlir
%34 = ttg.convert_layout %18 : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
%35 = ttg.convert_layout %33 : tensor<16x8xf16, #blocked> -> tensor<16x8xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
```

`%18/%33` 是加载后的 Blocked 值。这两个转换保持逻辑矩阵内容，改变持有元素的 lane 和局部槽。FP16 案例的 `kWidth=2` 让每个连续 K 小组包含两个元素，后端可以把两个 16 位值打包成一个 32 位操作数。

累加器 `%cst_3` 是 `tensor<16x8xf32,#mma>`。`tt.dot` 接收 A/B 的 dot 布局和累加器布局，输出仍是 `#mma`，因此后续 K 块可以直接接着累加。

### 2.2 同一个父布局怎样约束两份输入

[NVIDIA dot 布局转换](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L1095)根据操作数位置构造基本 tile：

```cpp
if (isA) {
  tileShape[rank - 2] = instrM;
  tileShape[rank - 1] = kWidth * kTileMultiplier;
} else {
  // Hopper takes the rhs via shared memory
  assert(mma.isAmpere());
  tileShape[rank - 2] = kWidth * kTileMultiplier;
  tileShape[rank - 1] = 8;
}
```

在本例中 `instrM=16、kWidth=2、kTileMultiplier=8`，所以得到 A 的 `16×16`、B 的 `16×8`。随后 `getOrderForDotOperand` 将 A 的列、B 的行作为 K 方向，交给相同的 `nvidiaMmaTile` 构造函数。

## 3. lane、局部槽与矩阵坐标

### 3.1 槽位按哪些维度展开

[nvidiaMmaTile](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L1027)按以下次序组合寄存器与 lane 的映射：

```cpp
ctaLayout = ctaLayout *
            LinearLayout::identity1D(kWidth, S("register"), dimNames[inner]) *
            LinearLayout::identity1D(4, S("lane"), dimNames[inner]) *
            LinearLayout::identity1D(8, S("lane"), dimNames[outer]) *
            LinearLayout::identity1D(m / 8, S("register"), dimNames[outer]) *
            LinearLayout::identity1D(n / (kWidth * 4), S("register"),
                                     dimNames[inner]);
```

先放内维的 2 个局部元素，再用 4 个 lane 扩展内维，用 8 组 lane 扩展外维，剩余范围继续放进局部槽。`inner/outer` 的选择让同一规则分别描述 A 的 K/M、B 的 K/N，以及 C 的 N/M。

原生 `toLinearLayout` 得到的基本映射如下。向量的两个分量就是对应矩阵的两个坐标，每一列依次对应输入的低位到高位：

| 对象 | register 位的基向量 | lane 位的基向量 |
|---|---|---|
| A，坐标 `(m,k)` | `(0,1)、(8,0)、(0,8)` | `(0,2)、(0,4)、(1,0)、(2,0)、(4,0)` |
| B，坐标 `(k,n)` | `(1,0)、(8,0)` | `(2,0)、(4,0)、(0,1)、(0,2)、(0,4)` |
| C/D，坐标 `(m,n)` | `(0,1)、(8,0)` | `(0,2)、(0,4)、(1,0)、(2,0)、(4,0)` |

这些基向量与[Linear Layout](./linear.md)采用相同含义。例如 A 的 register bit 1 贡献行偏移 8，lane bit 2 贡献行偏移 1。完整原生枚举保存在[片段映射](../../../../../examples/triton/results/matrix_fragments/instruction/maps.json)。

### 3.2 一个 lane 的全部片段

令 `g=lane//4`、`t=lane%4`。C 的四个槽依次为：

```text
slot 0: (g,   2t)       slot 1: (g,   2t+1)
slot 2: (g+8, 2t)       slot 3: (g+8, 2t+1)
```

取 lane 5，即 `g=1、t=1`。三份片段的完整槽表为：

| slot | A 的 `(m,k)` | B 的 `(k,n)` | C/D 的 `(m,n)` |
|---:|---|---|---|
| 0 | `(1,2)` | `(2,1)` | `(1,2)` |
| 1 | `(1,3)` | `(3,1)` | `(1,3)` |
| 2 | `(9,2)` | `(10,1)` | `(9,2)` |
| 3 | `(9,3)` | `(11,1)` | `(9,3)` |
| 4 | `(1,10)` | — | — |
| 5 | `(1,11)` | — | — |
| 6 | `(9,10)` | — | — |
| 7 | `(9,11)` | — | — |

![lane 5 的输入片段和输出片段](../images/mma-fragment-lane5.svg)

蓝色标出 lane 5 持有的元素。红框跟踪 `D[1,2]` 的一个乘积：`A[1,0]` 由 lane 4 提供，`B[0,2]` 由 lane 8 提供，累加后的结果由 lane 5 接收。随着 K 变化，其他 lane 继续提供这一行和这一列所需的元素。

因此，片段的含义是 warp 共同执行指令时各线程的输入/输出接口。MMA 把这些接口组成完整矩阵计算；逐元素运算那种“本线程两个槽直接相乘”的规则无法描述这项协作。

## 4. 从片段元素到 MMA 参数

### 4.1 两个 FP16 元素打包进一个参数

A 的 8 个 FP16 元素被打包成四个 32 位参数，B 的 4 个元素被打包成两个参数。FP32 累加器每元素占一个 32 位参数。

[MMAv2.cpp 的操作数整理](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAv2.cpp#L85)先解出局部元素，再计算每个参数容纳的元素数：

```cpp
auto bitwidth = eltTy.getIntOrFloatBitWidth();
auto numElemsPerVec = std::max(32 / bitwidth, 1u);
auto vecTy = vec_ty(eltTy, numElemsPerVec);
```

对 FP16，`numElemsPerVec=2`。`packVec` 将这两个元素装进向量并 bitcast 成 i32，保留它们的位模式。以 lane 5 为例，A 的第一个参数装 `A[1,2]/A[1,3]`，第二个装 `A[9,2]/A[9,3]`，后两个装 K=10/11 的对应元素。

### 4.2 一条真实 PTX 的参数组

[单 warp PTX](../../../../../examples/triton/results/matrix_fragments/instruction/kernel.ptx)中实际出现：

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 { %r13, %r14, %r15, %r16 }, { %r17, %r18, %r19, %r20 }, { %r21, %r22 }, { %r13, %r14, %r15, %r16 };
```

从左到右四组分别是 D、A、B、C。D/C 使用同组寄存器，表示更新累加器；A 有四个打包参数、B 有两个，正好对应前面的元素数量。PTX 的寄存器名是编译产物中的局部名称，矩阵坐标由片段布局和指令契约决定。

这份显式布局输入采用通用布局转换路径，实际 PTX 用 shared store/load 准备片段，再转换输出。指令前的 A 加载包含 `ld.shared.v2.b32`，B 加载包含 `ld.shared.v2.b16`。整个 kernel 的暂存资源为 512 字节。如何把供数整理成适合 `ldmatrix` 的专用路径，将在[矩阵 lowering](../codegen/matrix.md)中继续追踪。

## 5. 多 warp 与重复指令

### 5.1 `32×32×32` program 的分区

第二份[实际输入](../../../../../examples/triton/results/matrix_fragments/program/input.mlir)保持 FP16/FP32，使用 `warpsPerCTA=[2,2]`。C 的原生基向量增加了：

```text
register: (0,1), (8,0), (0,16)
lane:     (0,2), (0,4), (1,0), (2,0), (4,0)
warp:     (0,8), (16,0)
```

warp 的低位扩展 N，高位扩展 M；register 的第三位再把 N 扩展 16。每个 warp 的输出分工为：

| warp | M 范围 | N 范围 |
|---:|---|---|
| 0 | 0–15 | 0–7、16–23 |
| 1 | 0–15 | 8–15、24–31 |
| 2 | 16–31 | 0–7、16–23 |
| 3 | 16–31 | 8–15、24–31 |

每 warp 有两个 N tile，每个 tile 沿 K=0–15 和 K=16–31 累加，所以每 warp 执行四次 MMA。PTX 静态文本里有四条 MMA，四个 warp 执行这组指令，共完成先前计算的 16 份 tile 工作。

### 5.2 A/B 复用怎样表现为布局副本

A 的原生 warp 基向量是 `(0,0)、(16,0)`：warp 0/1 取得相同 A 行，分别乘 B 的不同列；warp 2/3 同理。B 的 warp 基向量是 `(0,8)、(0,0)`：warp 0/2 取得相同 B 列，分别参与不同 A 行的输出。

[原生映射](../../../../../examples/triton/results/matrix_fragments/program/maps.json)枚举出 A、B 各 2048 个硬件位置，对应各自 1024 个逻辑元素；每个输入元素有两个 warp 副本。C 的 1024 个硬件位置则分别对应 1024 个输出。

这说明矩阵复用有两层：不同 warp 可以持有同一输入片段，在各自的输出上使用；同一 warp 顺序计算不同 N tile 时，也可以继续使用相同 A 参数。布局决定副本的位置，具体指令序列决定局部参数的复用。

### 5.3 lowering 怎样枚举重复 tile

[MMAv2.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAv2.cpp#L744)从 shape、类型、kWidth 和父 MMA 布局求 `repM/repN/repK`，再发出：

```cpp
for (int b = 0; b < repBatch; ++b)
  for (int k = 0; k < repK; ++k)
    for (int m = 0; m < repM; ++m)
      for (int n = 0; n < repN; ++n) {
        callMma(b, m, n, k);
      }
```

这里每 warp 的 `repM=1、repN=2、repK=2`。真实 PTX 中第一、二条 MMA 共用 `%r11..%r14` 这组 A 参数，分别与不同 B 参数计算两个输出 tile；第三、四条换用下一份 K 的 A/B，继续更新原来的两组累加器。复用和累加都能在参数列表中直接对照。

## 6. 核对与局部任务

[观察程序](../../../../../examples/triton/matrix_fragments/observe.py)通过 Triton 原生绑定转换布局，枚举完整所有者表，并编译两种完整 kernel。主例和改变 warp 网格的练习共完成 40 组 GPU 矩阵检查：满块、M/N/K 尾部、1×1、K=0、M=0，使用小整数随机值和坐标相关输入；与 FP64 参考逐元素完全相同，未写区域的哨兵保持。

在 blog 根目录、GPU 环境运行：

```bash
python examples/triton/matrix_fragments/observe.py --check --out examples/triton/runs/matrix-fragments
```

`maps.json` 保存编码、基向量和所有者坐标；`input.mlir`、LLVM IR、PTX 保存完整编译结果。加入 `--triton-opt` 可另存原生 lowering。安装和原生路径见[构建指南](../guides/source_build.md)。

1. 用单指令映射求 `A[9,10]`、`B[11,3]`、`D[9,6]` 的 lane 与 slot，再到 `instruction/maps.json` 核对。说明这三个位置是否必须由同一个 lane 持有。
2. 保持 program 的 `32×32×32`，改用 `--warp-grid 1 4 --check`。先推导输出按 warp 怎样分布、哪些输入在 warp 间有副本，以及每 warp 的 MMA 次数；再比较 `program/maps.json`、PTX 与数值结果。

这组实验关注片段契约与生成过程，未作吞吐测量。Hopper WGMMA 的 shared 描述符和 Blackwell 的 Tensor Memory 在[现代矩阵架构](../backends/hopper_blackwell.md)按各自协议展开。

片段的硬件契约可对照 [PTX m16n8k16](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float)；本篇表格和图由固定 Triton 3.8.0 的原生映射生成，完整版本与命令见[实验说明](../../../../../examples/triton/matrix_fragments/README.md)。
