---
title: 从 HIVM 矩阵操作到库调用与目标约束
description: 拆开一条矩阵调用的符号和实参，沿 V220 模板重算分段，判断验证器与库函数各自需要哪些信息。
keywords: HIVM、hivm.hir.matmul、ODS、库函数、OpWithLibraryFunction、矩阵分块、Verifier、布局约束
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<span id="目标方言如何表达与核查机器约束"></span>

# 从 HIVM 矩阵操作到库调用与目标约束

前三节从一块矩阵推到三次局部装载。如果调度器只交给后端一条矩阵乘法，里面并没有写“分三段”，那谁来决定一段装多少？

从 AscendNPU-IR 的[一条转换测试](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/HIVMToStandard/HIVMToStandard/matmul.mlir#L1-L18)开始。下面只摘出第一条操作，缩短三个值的名字。A、B 和 C 都在全局存储，都是 $16\times16$ 的 FP16 矩阵。

```mlir
hivm.hir.matmul
  ins(%a, %b : memref<16x16xf16, #hivm.address_space<gm>>,
               memref<16x16xf16, #hivm.address_space<gm>>)
  outs(%c : memref<16x16xf16, #hivm.address_space<gm>>)
  descale_mode = #hivm.descale_mode<DescaleNull>
```

这里的 `outs` 给出写入位置。操作里没有返回一个新张量，也没有记录 L0A 半区的大小。下面先沿 `-convert-hivm-to-std` 读到外部调用，再换到库的一侧，看哪些决定留给了实现。

## 矩阵操作的验证器检查什么 {#一个实际验证器所检查的事}

[操作定义](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMMacroOps.td#L557-L594)列出了 A、B、C 和可选的偏置、转置标记、缩放与分块信息。[`MatmulOp::verify`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/HIVMMacroOps.cpp#L1208-L1228)检查 A、B 存在且都是二维，再分别检查缩放、偏置与分块参数。这里 `DescaleNull` 表示关闭这项缩放，操作没有给出偏置和分块参数。

若给它加上 `block_sizes`，操作定义允许传入一串 i64 值。[额外的检查](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/HIVMMacroOps.cpp#L181-L202)规定非空时必须给出三个，依次表示 blockM、blockN、blockK。也不能同时再传一份打包的 `tiling_params`。至于这三个整数能否让累加块装进 L0C，光靠个数检查还得不出结论。

## 一条操作怎样分成函数名和实参

[转换模式](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/HIVMToStandard/HIVMToStandard.cpp#L776-L796)要求操作已经缓冲化。它做了两件可以分别追踪的事。

**传哪些值。** 先把 A、B、C 排进实参表。若有偏置、启用的缩放数据或打包参数，再按顺序追加。本例到 C 就结束，返回类型列表为空。计算结果仍写进调用者的 C。

**调用哪个函数。** 模式通过 `OpWithLibraryFunction` 查询名字。[矩阵操作的接口实现](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp#L1164-L1168)将查询交给[名称构造函数](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp#L505-L565)。顺着上面的输入可拼出测试期望的符号。

```text
matmul_Xbias_Xdescale_XtransposeA_XtransposeB_TAhalf_TBhalf_TChalf
```

`Xbias`、`Xdescale` 说明这里无需读取偏置与缩放数据，`XtransposeA`、`XtransposeB` 选择两侧都不转置。末尾三项给出三个缓冲区的元素类型。在测试的[下一条操作](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/HIVMToStandard/HIVMToStandard/matmul.mlir#L20-L26)中加入 FP16 偏置，名字里的 `Xbias` 变成 `bias_TBIAShalf`，实参表也从三个变成四个。只改调用名字会让函数找不到偏置数据。

那两个 16 去了哪里？[创建声明和调用的代码](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/HIVMToStandard/HIVMToStandard.cpp#L69-L140)把形状、偏移与步长改为动态，保持阶数、元素类型与存储空间。以下把上面的长名字缩写为 `@kernel`，只画出一个实参的转换和调用关系。

```text
%a     : memref<16x16xf16, #hivm.address_space<gm>>
   │ memref.cast
%a_dyn : memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>

func.call @kernel(%a_dyn, %b_dyn, %c_dyn)   →   写入 C
```

[`func.call` 替换了原操作](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/HIVMToStandard/HIVMToStandard.cpp#L207-L222)。同样的函数声明可以接收不同形状，具体的行列数仍在[描述符](../buffers/abi.md)里。`memref.cast` 没有搬运元素，也不会把一块跨步的视图变成连续矩阵。

## 显式分块为什么还要能读出常量

现在只改变分块信息。打包的 `tiling_params` 会随调用传入，函数名用 `_TT` 加上参数元素类型标识这条路径。显式的三个 `block_sizes` 却没有排进上面的实参表。它们去了哪里？

假定这三个值分别由 i64 常量 128、256、160 定义。名称构造函数会依次拼上 `_128_256_160`。这里是在推演命名规则，没有据此假定库里一定有这项实现。要在同一份测试里找有显式参数的实例，可以看[共享这段逻辑的 `mix_matmul`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/HIVMToStandard/HIVMToStandard/matmul.mlir#L110-L130)。它的符号中有连续的 `_128_256_256_128_256_64`，前三项来自 `block_sizes`，后三项来自 `process_sizes`。

把第一个常量换成未经折叠的 `arith.addi`，让它计算 $64+64$，结果类型仍为 i64。

- 对前面的数量检查，仍然有三个值。
- 对[提取整数的函数](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/HIVMImpl.cpp#L675-L689)，定义操作必须是 `arith.constant`。它不会递归计算这次加法。[调用处](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp#L54-L60)直接断言提取成功。

**能证明值恒为 128，与名称构造器能直接读出 128，是两个不同条件。** 若这条路径依赖前面的常量折叠，就要确保折叠已经发生。若值确实要到运行时才知道，就得选择支持这种传参的实现，或在进入此模式之前给出诊断。断言本身没有提供回退路径。

## 从 C 接口追到 V220 的分块选择

回到开头没有显式分块的三实参调用。新建外部函数声明时，转换还请求了 C 接口。在库源码里展开[注册宏](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/MacroUtils.h#L54-L70)，可以找到同一符号加上 `_mlir_ciface_` 前缀的[三指针入口](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/lib/Cube/GlobalMmad.cpp#L176-L183)。

可以用[第 44 章的 C 接口约定](../buffers/abi.md)理解这个前缀。这次调用方向反了。第 44 章的宿主需要调用一段有函数体的 MLIR 程序。这里的 MLIR 程序要调用外部库，只有库函数声明。单独用 MLIR 20.1.8 对[相同形状的外部声明](../../../../../examples/mlir/tensor-compiler/device/external.mlir)做 `-convert-func-to-llvm`，可以看到[包装代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp#L178-L244)把三套展开的字段装回描述符，拿三个指针调用带前缀的函数。这个小实验用了默认存储空间，只验证接口约定。

这里要分清两份证据。上游测试指定 `Ascend950PR_9589`，其中的 `CHECK` 给出预期调用。下面读的是同一源码版本中的 **V220 模板**。用函数名和描述符可以对读两端的约定。我们没有在该测试目标上运行转换并链接这份模板。

[两侧不转置的实现](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/lib/Cube/GlobalMmad.cpp#L42-L81)从 `aligned + offset` 取得各自起点，从 A 的两维取得 M、K，从 B 的第二维取得 N。对于这里的 `half`，它选择 ND 布局、`float` 累加、`half` 输出。`TChalf` 告诉我们最终写回什么类型，不能由它推出累加也用半精度。实现按选定的矩阵布局计算后续地址，支持动态尺寸也不意味着可以忽略实际步长。

[`GemmKernel`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/lib/Cube/GlobalMmad.cpp#L24-L40) 把分块参数交给 `GemmCore`。后者再根据[块坐标和实际边界](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/core/gemm_core.h#L102-L156)进入前面读过的 `Mma` 与 `EpilogueStore`。

沿 `calcTiling` 读出 `mTile=256, kTile=256, nTile=128`。注意源码按 M、K、N 组织局部坐标。本章一直用 M、N、K，换成这个顺序，名义块为 $(256,128,256)$。在最初的 16 阶方阵上，三个方向都只有一个小块，很难看出选择它的后果。

现在把矩阵尺寸换回[第 58.2 节](./capacity.md)的 $(128,256,145)$。对照[输出块的划分](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/swizzle.h#L110-L121)和[内层装载](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/tile/mma_tile.h#L83-L99)，分别算一次。

| 按 M、N、K 描述 | 第 58.2 节手选方案 | 代入这份模板的入口参数 |
|---|---|---|
| 名义块 | 128、256、160 | 256、128、256 |
| 每块有效输出 | 一块，128 行 256 列 | 两块，各 128 行 128 列 |
| 每个 L0 半区允许的最大 K | A 允许 128，B 允许 64 | A、B 都允许 128 |
| 每块内的有效 K 分段 | 64、64、17 | 128、17 |

[上游分块函数的 CPU 对照](../../../../../examples/mlir/tensor-compiler/device/grid.cpp)会给出两次 `128 128 145`，分别对应前后 128 列。模板沿 N 切开，A 的行数仍是 128，而 B 的宽度减半。B 的半区一次能装 $16384/128=128$ 行，原先卡在 64 的限制就消失了。L1 的槽距仍按[名义块](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/mma_block.h#L71-L84)预留，两对输入需要 $2\times2\times(256+128)\times256=393216$ 字节，即 384 KiB。

于是[上一节图中的交接](./flags.md)也改变了。对每个输出块，MTE1 只需把两对半区各填一次，最末段在半区 1。MTE1 读完第二段便能分别归还 L1 的 A、B 区。M 仍要保留第一段的部分和，直到最后 17 项也加进去，才能通知 FIX 写回。少了一次块内复用，却多了一个输出块，单看段数无法判断哪个方案更快。

## 目标约束应当保留在哪一层 IR {#让信息活到使用它的阶段}

回看这门课用过的几种表示。若要扩展后端，可以按信息的使用者作选择。

| 想保留的事实 | 一种表达方式 | 仍要落实的责任 |
|---|---|---|
| 哪几项参与归约，输出块需要哪些输入 | 结构化操作的索引映射和迭代器 | 分块不漏项，初值仅合入一次 |
| 一个对象属于哪类存储 | 带内存空间与布局的视图 | 实际分配、物理跨度、别名与寿命 |
| 指定目标允许多大的块 | 由目标接口返回容量和粒度，供调度查询 | 在具体形状上验算，动态量需守卫或回退 |
| 哪个单元何时可以读写 | 专用搬运、矩阵及事件操作，或有明确契约的模板 | 填充、通知配对、跨轮复用与最终写回 |

这里的目标查询是设计选择。实际代码也能把一部分约束封在模板内。封装得越多，调用者越需要可信的适用条件。若只留下一个看不见读写范围的外部调用，第 56 章那类优化就很难证明能安全地移动等待。

## 动态行数下的 L0C 容量检查与回退 {#在降低之前保留一个可以拒绝的点}

回到手选方案，设输出块的有效行数 M 直到运行时才知道。后端仍想让这个块覆盖全部 256 列，按本章模型预留一块 FP32 累加区。正整数 M 必须满足

$$
4\cdot16\lceil M/16\rceil\cdot256\le131072
\quad\Longleftrightarrow\quad M\le128 .
$$

一个能静态证明行数上界的分析，可以直接消去这项检查。证明不了时，可以在进入该候选前守卫并另备切分，也可以拒绝这次特化。三种做法都要再处理其他资源。这与前面做转换时的合法性判断相通。只有知道具体目标需要保留哪些事实，才能决定什么时候可以扔掉原来的表示。

第 54 章里，漏掉一个没有输入的线程会丢失必须交付的零。到这里，漏掉一条归还通知就会失去重用旧位置的依据。两个程序的共同处在于，每次读取都得有正确的来源，并且在读完之前那份值必须还在。机器改变后，找来源和证明这段寿命的方法也随之改变。
