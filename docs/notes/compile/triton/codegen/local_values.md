---
order: 10
title: 从分布式块值到线程局部代码
---

# 从分布式块值到线程局部代码

TTGIR 的一条 `arith.addf` 可以同时描述 128 个元素的加法。GPU 上执行这段程序的却是许多线程：每个线程只拿到其中几个元素，分别完成计算。**从块运算生成线程程序，就是本节要连接的两种表示。**

这一步已经有了布局。布局回答每个线程持有什么；LLVM lowering 据此决定本线程需要几个值，再把块运算展开成这些值上的操作。一次逐元素计算的交接是：

```text
带布局的张量类型          本线程的 LLVM 值           本线程的运算
 tensor<128xf32, L>  →  4 个 f32 组成的聚合值  →  逐槽乘法、加法
          │                     │                         │
  哪些元素归本线程        字段编号对应局部槽位          结果交给后续运算或 store
```

[Linear Layout](../layouts/linear.md)建立的“槽位、lane、warp → 元素坐标”映射，在这里变成具体代码。[布局转换](../layouts/conversions.md)解决线程之间如何交换值；本节先把同一线程内部的计算讲完整。

## 1. 分布式张量与线程局部值

这项 lowering 的依据是一个逐元素不变量：某个线程槽位若代表坐标 i，生成的该槽结果就应等于原块运算在 i 上的结果。于是把同一坐标的各输入排到对应槽位，再调用标量运算，就能得到一个线程的程序；所有线程共同覆盖逻辑块。

类型转换负责提供局部值的容器，操作转换负责重建计算，布局负责解释字段的坐标身份。三个部分必须协同：字段数量一致只能保证代码能连接，同号字段还必须对应同一个元素。归约和矩阵操作会跨元素组合，所以需要自己的通信与片段规则；下面的公共逐元素规则处理的是可以按坐标独立展开的计算。

### 1.1 每个线程究竟持有几个元素

下面是一个完整的 TTGIR 设备函数，计算逐元素的 `x * scale + bias`。三个输入都含有 128 个 FP32 元素，使用相同布局：

```mlir
#layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func private @affine(%x: tensor<128xf32, #layout>, %scale: tensor<128xf32, #layout>, %bias: tensor<128xf32, #layout>) -> tensor<128xf32, #layout> {
    %p = arith.mulf %x, %scale : tensor<128xf32, #layout>
    %r = arith.addf %p, %bias : tensor<128xf32, #layout>
    tt.return %r : tensor<128xf32, #layout>
  }
}
```

一个 warp 有 32 个线程。布局先让各线程持有一个相邻元素，再以 32 个元素为一轮重复分配，直到覆盖整个 128 元素块。记 lane 为 ℓ、局部槽位为 r，分配公式是：

```text
元素下标 i = ℓ + 32r
ℓ = 0..31，r = 0..3
```

因此 `sizePerThread = [1]` 描述布局中先分给单线程的连续元素数；覆盖整个 shape 后，一个线程实际持有四个元素。例如 lane 3 的三个输入分别是：

| 槽位 r | x 的值 | scale 的值 | bias 的值 | 应计算的结果 |
|---|---|---|---|---|
| 0 | x[3] | scale[3] | bias[3] | x[3] × scale[3] + bias[3] |
| 1 | x[35] | scale[35] | bias[35] | x[35] × scale[35] + bias[35] |
| 2 | x[67] | scale[67] | bias[67] | x[67] × scale[67] + bias[67] |
| 3 | x[99] | scale[99] | bias[99] | x[99] × scale[99] + bias[99] |

三个操作数的同号槽位表示同一个逻辑位置，这正是逐槽计算成立的原因。把其中一个输入换成另一种布局时，要先让元素位置对应起来；这会引出上一章的 `convert_layout`。

### 1.2 张量类型转换为四字段 struct

[`convertTritonTensorType`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/TypeConverter.cpp#L48)实际执行以下转换：

```cpp
Type eltType = convertType(type.getElementType());
unsigned numElementsPerThread = getTotalElemsPerThread(type);
SmallVector<Type, 4> types(numElementsPerThread, eltType);
return LLVM::LLVMStructType::getLiteral(ctx, types);
```

先转换元素类型，再取得当前 shape 与布局对应的每线程元素数，最后把这些元素组织成一个 LLVM 聚合类型。本例得到：

```mlir
!llvm.struct<(f32, f32, f32, f32)>
```

这个类型表达“本线程的四个值”。**逻辑张量的 128 个元素分布在整个 warp 上，每个线程执行同一份包含四个字段的程序。** LLVM struct 将多个 SSA 值组合成一个值，方便替换原来的一条张量结果。

下标的含义仍由布局决定。将 `sizePerThread` 改为 `[4]` 后，lane 3 持有的是 `[12,13,14,15]`，但 LLVM 类型仍是四个 `f32`。类型转换只需要记录字段的数量和类型；具体元素身份在生成索引以及重排局部值时使用。

## 2. 逐元素 Pattern 怎样生成计算

### 2.1 原操作与 adaptor 各自提供什么

MLIR 的 Dialect Conversion 会用目标表示替换原来的操作和结果。处理 `arith.mulf` 时，Pattern 同时取得：

- 原操作 `op`：保留 `tensor<128xf32, #layout>`，供规则查询结果类型、布局及分析事实。
- 转换操作数 `adaptor`：提供 `%x`、`%scale` 在目标 IR 中对应的四字段 LLVM 值。

前一个 Pattern 产生的 LLVM 结果，经转换框架的值映射交到消费者的 adaptor。生成的乘法因此能够直接引用已经转换好的值。这里并没有重新读取一次输入张量。

NVIDIA 在[逐元素规则注册处](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/ElementwiseOpToLLVM.cpp#L892)将两类操作配对：

```cpp
POPULATE_OP(arith::AddFOp, LLVM::FAddOp);
POPULATE_OP(arith::MulFOp, LLVM::FMulOp);
```

配对选择单个元素采用哪一种目标操作。拆分张量、逐槽调用和组合结果由公共的 `ElementwiseOpConversionBase` 完成。

### 2.2 按槽位收集操作数

公共 Pattern 从 adaptor 中依次取出两个输入。下面是[真实的拆包循环](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h#L117)：

```cpp
SmallVector<SmallVector<Value>> allOperands;
for (auto operand : adaptor.getOperands()) {
  auto subOperands = unpackLLElements(loc, operand, rewriter);
  allOperands.resize(subOperands.size());
  for (auto v : llvm::enumerate(subOperands))
    allOperands[v.index()].push_back(v.value());
}
```

`unpackLLElements` 把一个 struct 拆成字段列表。第一次循环处理 x，第二次处理 scale，最终得到的 C++ 容器按**槽位**排列：

```text
allOperands[0] = [x 的字段 0, scale 的字段 0]
allOperands[1] = [x 的字段 1, scale 的字段 1]
allOperands[2] = [x 的字段 2, scale 的字段 2]
allOperands[3] = [x 的字段 3, scale 的字段 3]
```

C++ 代码在编译时构造这份列表；生成程序中的 `llvm.extractvalue` 取出各字段。实际 [lowered.mlir](../../../../../examples/triton/results/local_values/strided/lowered.mlir) 开头包含：

```mlir
%0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32, f32, f32)>
%1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32, f32, f32)>
%2 = llvm.extractvalue %arg0[2] : !llvm.struct<(f32, f32, f32, f32)>
%3 = llvm.extractvalue %arg0[3] : !llvm.struct<(f32, f32, f32, f32)>
%4 = llvm.extractvalue %arg1[0] : !llvm.struct<(f32, f32, f32, f32)>
%5 = llvm.extractvalue %arg1[1] : !llvm.struct<(f32, f32, f32, f32)>
%6 = llvm.extractvalue %arg1[2] : !llvm.struct<(f32, f32, f32, f32)>
%7 = llvm.extractvalue %arg1[3] : !llvm.struct<(f32, f32, f32, f32)>
```

其中 `%arg0` 对应 x，`%arg1` 对应 scale。对 lane 3 而言，`%0` 和 `%4` 分别是 x[3] 和 scale[3]；换成 lane 4 执行同一段代码时，它们表示 x[4] 和 scale[4]。

### 2.3 生成标量操作，再组成结果

`createDestOps` 取得一组操作数，建立对应的 LLVM 运算。普通乘法一次处理一个槽位；公共驱动重复调用，生成四个结果：

```mlir
%8 = llvm.fmul %0, %4 : f32
%9 = llvm.fmul %1, %5 : f32
%10 = llvm.fmul %2, %6 : f32
%11 = llvm.fmul %3, %7 : f32
```

这些语句是 C++ 循环生成的展开结果。运行时每个线程依次执行自己的四次乘法。

`arith.mulf` 原来只有一个张量结果 `%p`，转换框架也需要一个值来替换它。因此 [`packLLElements`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/Utility.cpp#L1031) 把四个标量重新组成 struct：

```mlir
%12 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
%13 = llvm.insertvalue %8, %12[0] : !llvm.struct<(f32, f32, f32, f32)>
%14 = llvm.insertvalue %9, %13[1] : !llvm.struct<(f32, f32, f32, f32)>
%15 = llvm.insertvalue %10, %14[2] : !llvm.struct<(f32, f32, f32, f32)>
%16 = llvm.insertvalue %11, %15[3] : !llvm.struct<(f32, f32, f32, f32)>
```

每条 `insertvalue` 建立一个新的聚合 SSA 值，保留之前已填写的字段；四个字段全部填好后，`%16` 就是 `%p` 的目标表示。公共驱动最后执行：

```cpp
resultVals = maybeDeduplicate(op, resultVals);
Value view = packLLElements(loc, this->getTypeConverter(), resultVals,
                            rewriter, resultTy);
rewriter.replaceOp(op, view);
```

接着转换 `arith.addf`：它的 adaptor 取得 `%16` 和 bias 的 struct，按同一流程拆包、逐槽加法、打包。由此，前一条块运算的结果就接到了后一条块运算。

## 3. 聚合包装怎样被简化

### 3.1 中间字段直接接续

原生 lowering 产生的代码先打包乘法结果，下一条加法又立即拆开它。这种局部关系很容易化简：取出刚刚写入字段 0 的值，得到的就是那次乘法结果。

对 `lowered.mlir` 执行 `--canonicalize --cse` 后，实际 [cleaned.mlir](../../../../../examples/triton/results/local_values/strided/cleaned.mlir) 中的加法为：

```mlir
%17 = llvm.fadd %9, %13 : f32
%18 = llvm.fadd %10, %14 : f32
%19 = llvm.fadd %11, %15 : f32
%20 = llvm.fadd %12, %16 : f32
```

这里 `%9..%12` 已直接指向四次乘法，`%13..%16` 是 bias 的四个字段。清理前后的静态操作数如下：

| 操作 | 初始 lowering | canonicalize + CSE 后 |
|---|---:|---:|
| `llvm.fmul` | 4 | 4 |
| `llvm.fadd` | 4 | 4 |
| `llvm.extractvalue` | 16 | 12 |
| `llvm.insertvalue` | 8 | 4 |

输入仍通过函数参数传入，返回值仍需组合，因此这份设备函数保留输入拆包与输出打包。中间结果的包装已经消掉。

### 3.2 重复值与重复计算

公共驱动中的 `maybeDeduplicate` 还会查询 AxisInfo。它要求操作无内存副作用、只有一个张量结果，并取得结果的 constancy。若一组元素已知相同，它通过 Linear Layout 找到代表槽位，让相关结果槽引用同一个计算值。

这会使其余重复计算失去使用者，随后由清理规则删除。例如一个线程持有四个广播得到的相同值，逐槽生成的相同计算可以汇合到一个结果。判断依据是**已证明的值相同关系**；仅仅采用相同元素类型和形状时，四个槽仍可能持有四个不同数值。

同一套逐元素框架也支持一次消费、产生多个槽位，供目标专用的打包指令使用。FP32 加法和乘法在本例中走逐标量路径；低精度算术的指令选择见[混合精度](../semantics/mixed_precision.md)。

## 4. 布局怎样成为索引代码

### 4.1 对值做计算与计算值的地址

前面的设备函数直接接收张量值，因此足以观察局部类型和计算。一个完整 kernel 还要从全局内存取得 x、scale、bias，并把结果写回 out。实验为这段计算补上 `make_range → splat → addptr → load/store`，保存为 [kernel.mlir](../../../../../examples/triton/results/local_values/strided/kernel.mlir)。其中读取 x 的部分是：

```mlir
%i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #layout>
%xbase = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
%xptr = tt.addptr %xbase, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
%xval = tt.load %xptr : tensor<128x!tt.ptr<f32>, #layout>
```

[`MakeRangeOpConversion`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/MakeRangeOpToLLVM.cpp#L25) 取得结果布局，用 `emitIndices` 生成本线程的坐标，再加上 range 起点：

```cpp
auto idxs = emitIndices(loc, rewriter, targetInfo, layout, ty, true);
unsigned elems = idxs.size();
SmallVector<Value> retVals(elems);
for (const auto &multiDim : llvm::enumerate(idxs)) {
  assert(multiDim.value().size() == 1);
  retVals[multiDim.index()] = b.add(multiDim.value()[0], start);
}
```

本例的四个坐标就是 `[ℓ, ℓ+32, ℓ+64, ℓ+96]`。`tt.splat` 将同一个基指针放进各槽，`tt.addptr` 将对应坐标变为指针偏移；load lowering 再生成实际读取。浮点乘加处理的是这些指针读出的值。

### 4.2 两种布局，计算相同而访存不同

将布局换成 `sizePerThread=[4]` 后，坐标变为 `[4ℓ,4ℓ+1,4ℓ+2,4ℓ+3]`。两种布局的对照结果是：

| 128 元素、1 warp | 间隔布局 `[1]` | 连续布局 `[4]` |
|---|---|---|
| lane 3 的局部元素 | 3、35、67、99 | 12、13、14、15 |
| 每输入的局部 LLVM 类型 | 四字段 struct | 四字段 struct |
| 本线程浮点乘法/加法 | 各 4 次 | 各 4 次 |
| 读取一个输入的 PTX | 4 条 `ld.global.b32` | 1 条 `ld.global.v4.b32` |
| 写出结果的 PTX | 4 条 `st.global.b32` | 1 条 `st.global.v4.b32` |
| shared / shuffle | 0 / 0 | 0 / 0 |

连续布局的输入具有 16 字节对齐，四个地址可以组合为一次向量访问。下面是该版本真实 PTX 中的一次加载：

```ptx
ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
```

**同样四个局部值，可以由不同的访问指令取得。** 逐元素 lowering 根据槽位产生计算，访存 lowering 根据地址、布局、对齐和 mask 安排访问宽度。下一章会详细推演后一个决定。

### 4.3 线程数改变每线程工作量

第三组实验保留 `sizePerThread=[1]`，把 `warpsPerCTA` 和模块 warp 数都改为 2。此时 64 个线程共同处理 128 个元素，每线程两个槽：

```text
i = 32w + ℓ + 64r
w = 0..1，ℓ = 0..31，r = 0..1
```

实际类型变为 `!llvm.struct<(f32, f32)>`，每线程只生成两次乘法、两次加法。整个 CTA 仍执行相同的 128 次乘法与加法。增加线程数改变了工作分配，也会影响资源和调度成本；性能需要用完整 kernel 测量。

## 5. 从 LLVM 局部值到 PTX

对完整 kernel 继续执行 LLVM 优化和 NVIDIA 后端代码生成，间隔布局得到以下四组乘加：

```ptx
mul.rn.f32 %r19, %r1, %r5;
mul.rn.f32 %r20, %r2, %r6;
mul.rn.f32 %r21, %r3, %r7;
mul.rn.f32 %r22, %r4, %r8;
add.rn.f32 %r13, %r19, %r9;
add.rn.f32 %r14, %r20, %r10;
add.rn.f32 %r15, %r21, %r11;
add.rn.f32 %r16, %r22, %r12;
```

读取 x 产生 `%r1..%r4`，读取 scale 产生 `%r5..%r8`，读取 bias 产生 `%r9..%r12`。乘法结果直接进入加法，最后四个结果交给 store。最初的张量操作至此落实为本线程的指令序列。

该实验关闭 `enable_fp_fusion`，使乘法与加法保持分开，便于对应两条 TTGIR 运算。浮点收缩选项会影响后端能否生成融合乘加及其舍入行为。

LLVM 聚合值服务于 IR 的组织，PTX `%r` 是虚拟寄存器名。最终物理寄存器分配还会考虑活跃区间和目标约束；多出的地址、谓词及临时值也会占用资源。布局能算出本线程要表示多少个张量元素，寄存器使用情况则继续在[寄存器压力](../memory/registers.md)中分析。

## 6. 观察与修改

三份输入位于 [观察实验](../../../../../examples/triton/local_values/observe.py)：[间隔布局](../../../../../examples/triton/local_values/strided.mlir)、[连续布局](../../../../../examples/triton/local_values/contiguous.mlir)、[两个 warp](../../../../../examples/triton/local_values/two_warps.mlir)。从 blog 根目录使用固定环境运行：

```bash
python examples/triton/local_values/observe.py
```

观察脚本输出原生布局映射、初始 lowering、清理结果以及完整 kernel 的 LLVM/PTX。命令和输入哈希保存在各组 `report.json`；默认运行结果写入 `examples/triton/runs/local_values/`。

先对照 `mapping.json` 的 lane 3，再查看 `lowered.mlir` 中的字段和乘加。最后看 `kernel.ptx.txt`，将本线程的四组或两组运算连起来。

两道修改题使用同一入口：复制一份 `.mlir`，修改后运行 `observe.py --input 修改后的文件 --output examples/triton/runs/local_values/variant`。

1. 把间隔布局的张量长度由 128 改为 256，保留一个 warp。先写出 lane 3 的全部下标，预测局部类型及乘加条数，再与原生结果比较。
2. 保留连续布局的形状与线程数，把所有 `f32` 改为 `f64`。预测 struct 字段数、元素类型及单次加载的元素数，再检查 LLVM 和 PTX。

## 7. 版本与验证范围

正文使用 Triton 3.8.0，源码固定到 `c01b6774b1865984607d89d89d3a10833de92037`，目标为 sm_89。三组主例均经原生 `triton-opt` lowering、清理及离线 LLVM/PTX 编译；布局坐标与独立公式核对。此实验未执行 GPU 数值或性能测试。

`@affine` 是用于观察局部类型的设备函数；其完整 lowering 还带有编译器补充的 shared/global scratch 指针参数。可启动 kernel 则使用四个全局指针传入数据。聚合值、全局指针、shared `memdesc` 各有自己的类型转换，不能把本例的四字段表示推广到全部 Triton 类型。
