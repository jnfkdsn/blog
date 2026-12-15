---
order: 30
title: AMD 后端：Wave、LDS 与 MFMA
---

# AMD 后端：Wave、LDS 与 MFMA

同一段块级程序可以交给不同 GPU 后端：数组的形状、索引和算术含义保留，线程分工、片上交换、矩阵指令和机器代码随目标改变。AMD 后端仍然使用 TTIR、TritonGPU 的布局和一部分共同分析，再通过 AMD 布局、操作与 lowering 接到目标指令。

比较这条路径，最有用的是看清哪些编译决定需要重新作出。一个 256 元素块用多少线程合作？矩阵片段怎样分到 lane？从全局装载布局换到片段布局时怎样交换数据？下面用 CDNA3 的 `gfx942` 与 CDNA4 的 `gfx950` 逐步回答。型号方面，MI300A/MI300X/MI325X 属于 CDNA3，MI350X/MI355X 属于 CDNA4，见 [AMD 架构说明](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/cdna/cdna-performance-model.html)。

## 1. 共同的块程序与目标相关的交接

先把共同的编译问题与目标机制对应起来。下表的 AMD 范围是本篇的 CDNA3/4，NVIDIA 以此前的常规 warp 与 MMA 路径为参照：

| 编译器需要安排什么 | NVIDIA 路径 | AMD CDNA3/4 路径 |
|---|---|---|
| 一组线程怎样分摊元素 | 32-lane warp | 64-lane wavefront；布局中的线程维度随之改变 |
| 线程间在哪里交接数据 | shared memory、shuffle、CTA 屏障 | LDS、DPP/其他 lane 交换、workgroup 屏障 |
| 每个线程与整组共享哪些值 | 每线程寄存器；目标也可提供 uniform 指令 | VGPR 保存逐 lane 值，SGPR 保存 wave 内一致的标量状态 |
| 矩阵指令接收怎样的片段 | MMA 及其操作数布局 | MFMA 及目标相关片段布局 |
| 怎样表示全局访问地址 | 全局指针与谓词访存；结构化访问还可走 TMA | 全局地址；满足分析条件时也可用 buffer resource 加逐 lane 偏移 |
| 目标程序怎样交付运行时 | LLVM/NVPTX → PTX → cubin → CUDA | LLVM/AMDGPU → AMDGCN → HSACO → HIP |

两边都要解决元素分配、通信和指令约束；差别会进入布局参数、uniform 值分析与目标 lowering。AMD 的 [CU 组成](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/cdna/compute-unit.html)解释了标量/向量执行与 LDS 的职责，后面的真实产物展示这些区别怎样改变生成程序。

AMD 的阶段注册为：

```text
Triton Python → TTIR
    → TTGIR：wave 布局、Coalesce、矩阵选择、布局转换、循环流水
    → LLVM IR：AMD 访存、交换、同步和矩阵 intrinsic
    → AMDGCN 汇编：目标指令选择、调度与寄存器分配
    → HSACO：汇编与链接得到的代码对象
    → HIP 运行时装载和启动
```

[compiler.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/amd/backend/compiler.py)的 `add_stages` 注册前五项；运行时装载发生在执行侧。与 NVIDIA 路径相比，Coalesce 和部分布局代数仍在共同框架里，矩阵编码与目标指令改由 AMD 后端提供。`make_ttgir` 还包含 AMD 的循环流水、布局转换移动、buffer 访存转换等处理。

例如，线程局部性决定哪些维度尽量留在线程内；矩阵选择引入 MFMA 的片段布局；后续布局转换把合并访存所需的分工接到这些片段。每一步都在处理同一个程序，只是逐步加入设备执行约束。

## 2. Wave 宽度怎样进入布局和归约

固定版本的 `HIPOptions` 根据目标架构设置 `warp_size`。这里两个 CDNA 目标都是 64 lane，`num_warps=4` 对应一个工作组的 256 个线程。这个参数随后传入 TTIR→TTGIR 转换，成为布局和 lowering 的依据。

256 元素求和的[真实 TTGIR](../../../../../examples/triton/results/amd_backend/gfx942_sum/ttgir.mlir)使用：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
```

按此一维布局，wave `w` 的 lane `l` 负责元素 `64w+l`。四个 wave 分别处理 `[0,63]`、`[64,127]`、`[128,191]`、`[192,255]`。每个 lane 先持有一个输入，wave 内归约得到四个部分和，再跨 wave 合并。

最终代码包含 wave 内 DPP 交换，以及 LDS 写入、工作组屏障和 LDS 读取。下面连续四条指令位于跨 wave 交接处：

```asm
ds_write_b32 v3, v2
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v0, v0
```

`ds_write_b32` 把各 wave 的部分和放到 LDS，`s_waitcnt` 等待相关访问完成，`s_barrier` 让工作组的参与线程到齐，再读取需要合并的部分和。编译元数据中的 shared 大小是 16 字节，对应四个 FP32 部分和。

这里可以看出共同归约算法与目标交换机制的分工：归约轴、参与元素和分层关系来自计算与布局；wave 内交换、跨 wave 存储和等待由目标 lowering 落实。改变 wave 宽度或 warp 数，会改变分层边界和每线程持值数。

## 3. 矩阵加速先选择片段，再准备输入

矩阵主例一次计算 `64×32` 的 A 与 `32×64` 的 B，输入 FP16，输出 FP32。它没有 K 循环，因此可以集中观察一块矩阵如何变成硬件片段。[实验函数](../../../../../examples/triton/amd_backend/observe.py)为：

```python
@triton.jit
def matmul(a,b,c):
    i=tl.arange(0,64);j=tl.arange(0,64);k=tl.arange(0,32)
    av=tl.load(a+i[:,None]*32+k[None,:])
    bv=tl.load(b+k[:,None]*64+j[None,:])
    value=tl.dot(av,bv)
    tl.store(c+i[:,None]*64+j[None,:],value)
```

### 3.1 架构、类型与 tile 共同决定指令

`AccelerateAMDMatmul` 先根据目标 ISA family 选择 MFMA 版本：CDNA3 对应版本 3，CDNA4 对应版本 4。`chooseMfmaInstruction` 再利用输出 M/N、输入类型、K 长度和可选的 `matrix_instr_nonkdim` 选择指令。

默认情况下，M、N 都至少为 32 时先考虑 32×32 片段；更小的形状继续选择其他受支持片段。选择器查询对应架构的指令表，还检查 K 是否能完整分成指令要求的 K 块。无法满足这条条件时，它保留可由其他路径处理的 dot，避免引入重复计算。

本例两个目标得到的编码分别为：

```mlir
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
```

```mlir
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
```

两者都让四个 wave 按 `[2,2]` 覆盖 64×64 输出，每个 wave 处理一个 32×32 子块。主要差别是一次矩阵指令覆盖的 K：CDNA3 为 8，CDNA4 为 16。因此相同 K=32，需要的矩阵指令次数不同。

`isTransposed` 决定累加片段采用的分布方式。lowering 会配合它交换矩阵指令的操作数并解释输出布局，使逻辑矩阵乘保持原来的含义。源码选择这种布局的理由是改善输出存储向量化；它属于编译器内部片段组织。

### 3.2 dot 的含义保留，类型携带新的分工

[矩阵 Pass 之前](../../../../../examples/triton/results/amd_backend/gfx942_matmul/before.mlir)，dot 的结果是普通 blocked 编码：

```mlir
%28 = tt.dot %26, %27, %cst, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
```

[矩阵 Pass 之后](../../../../../examples/triton/results/amd_backend/gfx942_matmul/mfma.mlir)，输入、累加值和结果转换成 MFMA 对应布局：

```mlir
%28 = ttg.convert_layout %cst : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #mma>
%29 = ttg.convert_layout %26 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
%30 = ttg.convert_layout %27 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
%31 = tt.dot %29, %30, %28, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x64xf32, #mma>
%32 = ttg.convert_layout %31 : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>
```

操作仍叫 `tt.dot`，但其 operand 和 result 的类型已经携带具体片段契约。`opIdx=0/1` 区分 A、B，`parent=#mma` 选择共同的矩阵布局，`kWidth=4` 描述输入片段中的 K 打包。后续 `MFMA.cpp` 根据这些信息抽取各线程的输入寄存器，形成目标 intrinsic。

关键源码：[AccelerateAMDMatmul.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/amd/lib/TritonAMDGPUTransforms/AccelerateAMDMatmul.cpp)中的 `getMfmaVersion`、`chooseMfmaInstruction` 和 `BlockedToMFMA`。这三处依次解释目标能力、指令选择、IR 改写，避免把“调用 MFMA”当成一个没有中间步骤的黑箱。

## 4. LDS 怎样连接装载布局与 MFMA 布局

全局访存希望相邻线程读取连续地址；MFMA 希望每个 lane 持有特定矩阵片段。两种分布不同的时候，编译器通过 LDS 重新分发数据。CDNA3 主例的[最终分配](../../../../../examples/triton/results/amd_backend/gfx942_matmul/allocated.mlir)包含：

```mlir
%26 = ttg.local_alloc %12 {allocation.offset = 0 : i32} : (tensor<64x32xf16, #blocked>) -> !ttg.memdesc<64x32xf16, #shared, #smem>
%27 = ttg.local_load %26 : !ttg.memdesc<64x32xf16, #shared, #smem> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
%28 = ttg.local_alloc %25 {allocation.offset = 0 : i32} : (tensor<32x64xf16, #blocked1>) -> !ttg.memdesc<32x64xf16, #shared1, #smem>
%29 = ttg.local_load %28 : !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
```

`local_alloc` 的输入按原装载布局写入 LDS，`local_load` 按 dot operand 布局取出。每项输入都需要 4096 字节，但两个分配的 `allocation.offset` 都是 0：A 已经读到线程寄存器后，它的 LDS 暂存可以交给 B 使用，最终共享分配总量为 4096 字节。

覆盖之前需要确保所有参与线程已完成 A 的读取。对应汇编在读 A、写 B 之间保留 `s_waitcnt` 和 `s_barrier`。这把前面学过的生命周期复用与同步接到了另一种 GPU：复用成立的依据仍是访问先后，目标指令负责等待和工作组协作。

LDS 内部还使用 swizzle 改变地址排列，降低并行访问 bank 的冲突。gfx942 和 gfx950 的最终 shared 编码不同，因为输入片段宽度和可用读取指令不同；gfx950 产物还能看到 `ds_read_b64_tr_b16`。原来的“选择片段 → 决定数据排列 → 生成读写”关系在这里表现为具体的目标差异。

## 5. 从线程片段到 MFMA 指令

32×32 的结果共 1024 个 FP32，分给一个 64-lane wave，每线程持有 16 个结果。gfx950 的 LLVM IR 因而用 `<16 x float>` 表示每线程累加器；每条 K=16 的指令为 A、B 各取八个 FP16：

```llvm
%74 = tail call <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.f16(<8 x half> %72, <8 x half> %49, <16 x float> zeroinitializer, i32 0, i32 0, i32 0), !dbg !23
%75 = tail call <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.f16(<8 x half> %73, <8 x half> %52, <16 x float> %74, i32 0, i32 0, i32 0), !dbg !23
```

第二条把第一条的结果 `%74` 继续作为累加器，完成总 K=32。最终汇编的一条指令为：

```asm
v_mfma_f32_32x32x16_f16 v[0:15], v[20:23], v[24:27], 0
```

`v[0:15]` 是每线程的 16 个 FP32 累加寄存器；两个四寄存器输入组各装八个 FP16。每个 wave 执行这条指令时，64 个 lane 共同提供完整输入片段并更新它负责的 32×32 输出。

对照两个目标，静态汇编中的指令数为：

| 配置 | 每条 MFMA 形状 | 每个 wave 的 MFMA 次数 |
|---|---|---:|
| gfx942，默认选择 | 32×32×8 | 4 |
| gfx950，默认选择 | 32×32×16 | 2 |
| gfx942，强制 16×16 非 K 维 | 16×16×16 | 8 |
| gfx950，强制 16×16 非 K 维 | 16×16×32 | 4 |

后两行每个 wave 仍负责同样的输出范围，只是把它分成更多 16×16 子块。次数要同时考虑 M/N 子块数和 K 分块数。例如 gfx942 的强制配置是四个输出子块，每个子块两次 K 累加，得到 8 次。

[MFMA.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp)按 batch、M、N、K 的片段重复次数循环，抽取当前 A/B 寄存器并调用 `generateMFMAOp`。更少的静态指令意味着每条指令覆盖更多计算；实际吞吐还取决于指令延迟、输入准备、寄存器与设备资源。

## 6. 同一后端里的另一项选择：buffer 访存

AMD 后端还可以把逐 lane 的完整指针改成“统一基址＋lane 偏移”。它适合所有线程从同一个对象出发、偏移范围可分析的情况，能够接到 buffer load/store 指令。

256 元素加法的[最终 IR](../../../../../examples/triton/results/amd_backend/gfx942_add/ttgir.mlir)含有：

```mlir
%1 = amdg.buffer_load %arg0[%0] : tensor<256xf32, #blocked>
%2 = amdg.buffer_load %arg1[%0] : tensor<256xf32, #blocked>
%3 = arith.addf %1, %2 : tensor<256xf32, #blocked>
amdg.buffer_store %3, %arg2[%0] : tensor<256xf32, #blocked>
```

这里偏移来自 `arange(0,256)`，编译器可以确定字节范围。`ConvertToBufferOps::canUseBufferOps` 检查指针是否由统一基址的 splat 加偏移得到，再通过范围分析或显式属性确认偏移可安全表示；满足条件才生成 `amdg.buffer_load/store`。最后 lowering 构造目标资源描述，并生成实际 `buffer_load_dword` 与 `buffer_store_dword`。

这种改写优化的是地址表示与访存指令选择。它和 Coalesce 配合：前者判断能采用哪种地址机制，后者优化 lane 访问的空间分布。源码入口为 [ConvertToBufferOps.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/amd/lib/TritonAMDGPUTransforms/ConvertToBufferOps.cpp)。

## 7. 对照与练习

[实验入口](../../../../../examples/triton/amd_backend/README.md)给出无需 GPU 的命令，[参考报告](../../../../../examples/triton/results/amd_backend/report.json)记录六个主例。两个目标的加法、归约、矩阵分别使用 0、16、4096 字节 LDS；完整路径均生成了 HSACO。

1. 用 `--nonk 16` 重新编译。根据输出 tile、wave 数和指令形状，先计算每个 wave 的 MFMA 次数，再对照 `mfma.mlir` 和汇编。解释 K 分块次数减少时，为什么总指令数仍可能增加。
2. 把 `row_sum` 的长度从 256 改为 128，保持四个 wave。观察有效参与的 wave、LDS 大小和最终跨 wave 合并。把逻辑元素数量、启动线程数量和实际参与归约的线程分别标出来。

## 8. 验证范围与进一步分支

本篇基于 Triton 3.8.0 固定源码，完成两个目标、三种程序及非 K 片段变体，共十二组离线编译；矩阵 Pass 前后 IR、LDS 分配、LLVM、AMDGCN 和 HSACO 均已取得。环境中没有 AMD GPU，数值执行、硬件计数和性能仍待对应设备验证。

有循环的矩阵还涉及 AMD 的软件流水、异步搬运和 block ping-pong；RDNA 目标则有不同的 wave 宽度与 WMMA 选择。这些分支继续使用“目标能力 → 片段/存储约束 → IR 变换 → 指令”的追踪方法，具体展开需要各自的输入和设备证据。
