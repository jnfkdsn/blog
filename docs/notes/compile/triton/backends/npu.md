---
order: 40
title: Triton-Ascend 与 NPU 编译职责
---

# Triton-Ascend 与 NPU 编译职责

GPU 后端把块值分配给 lane 和寄存器，再用线程间交换、片上存储与矩阵片段完成计算。面向昇腾的结构化路径首先保留块中的张量运算关系，把地址与 mask 恢复成视图、切片和搬运，再让目标编译器安排计算单元、片上空间及流水线之间的同步。

因此，迁移后端时要重新回答的核心问题是：**这块数据由哪个计算单元使用，它需要在哪种存储中，搬运何时完成，存储何时可以复用？** Triton DSL 继续提供块计算的语义，后端用适合 NPU 的表示逐步落实这些要求。

## 1. 两个工程怎样交接

[Triton-Ascend](https://github.com/triton-lang/triton-ascend)维护 Triton 到昇腾的适配和运行时；[AscendNPU-IR](https://github.com/Ascend/AscendNPU-IR)提供结构化优化、HIVM 目标表示及后续编译工具。前者负责产生后者可以处理的程序，并调用编译工具取得 NPU 二进制。

这里固定两个源码快照：Triton-Ascend `2badfc89e70a`，AscendNPU-IR `37c6ebc33d17`。下面的分支和操作都以这两个版本为依据。

```mermaid
flowchart TD
  A[Triton DSL] --> B[TTIR：块值、地址和 mask]
  B --> C[结构化适配：指针与范围分析、操作转换]
  C --> D[ttadapter：Linalg / HFusion / HIVM 等表示]
  D --> E[NPU 编译工具：存储、布局、搬运、同步和目标生成]
  E --> F[npubin]
  B -->|force_simt_only| G[专用 SIMT 编译分支]
  G --> F
```

`ttadapter` 是阶段产物的名字，内部可以同时含有多种 MLIR dialect。Triton-Ascend 的 [add_stages](https://github.com/triton-lang/triton-ascend/blob/2badfc89e70a9b7a5e88463a116c2feddce4b101/third_party/ascend/backend/compiler.py#L939)先注册 TTIR；常规分支注册 `ttir_to_linalg`，然后按 A2/A3 或 `compile_on_910_95` 选项选择二进制编译函数。`force_simt_only` 分支从 TTIR 进入另一条转换路径。

在常规 A2/A3 入口中，编译器把适配结果写成 `kernel.ttadapter.mlir`，拼接目标工具命令。工具为 `bishengir-compile` 时，它加入 `--enable-hfusion-compile=true` 和 `--enable-triton-kernel-compile=true`。这些选项会影响后续 Pass 选择。

## 2. 从块地址恢复视图、切片与张量运算

TTIR 中的一个指针块可能来自统一基址加 `row×stride+col`。GPU 可以直接分派这些地址给线程；结构化适配器还会尝试识别其中的形状、偏移和步长，从而用 `memref.reinterpret_cast` 或 subview 表示一整片数据。

这一步的收益是后续编译器能看到连续块及其迭代结构，选择成块搬运、分块和向量计算。代价与限制来自地址是否规则、mask 是否能恢复成连续区域，以及布局是否需要调整。

### 2.1 Load 与 store 怎样进入结构化表示

[LoadStoreConverter.cpp](https://github.com/triton-lang/triton-ascend/blob/2badfc89e70a9b7a5e88463a116c2feddce4b101/third_party/ascend/lib/TritonToLinalg/LoadStoreConverter.cpp)中的 `LoadConverter` 接收转换后的指针视图，为结果准备本地存储，生成复制或受 mask 约束的子视图复制，并通过 `bufferization.to_tensor` 接回张量使用者。标量访问有单独的处理分支。

`StoreConverter` 对无 mask 的张量写入生成：

```cpp
if (!mask) {
  auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, val, ptr);
  storeOp.setWritable(true);
  rewriter.eraseOp(op);
  return success();
}
```

`val` 是待写张量，`ptr` 是目标视图；`materialize_in_destination` 表达把张量结果放入指定存储的要求。后续 bufferization 与目标转换继续决定具体复制和搬运。

对于连续 mask，转换器先用 `MaskState` 分析有效区域，再取得源 tensor slice 和目标 memref subview，最后仍使用 `materialize_in_destination`。例如一个宽度16的块从全局位置16开始，张量长度为19，那么有效区域为本地 `[0,3)`；只向全局 `[16,19)` 写入。

如果 mask 选择的是 `0,2,4,6`，一段连续 subview 就无法准确表示原访问。适配 pipeline 因此还注册了离散 mask 和非结构化路径。先识别规则区域，再处理剩余访问，是这层表示选择的重要依据。

### 2.2 一个可以完整推演的地址规范化

上游的 [legal_stride.mlir](../../../../../examples/triton/results/npu_backend/legal_stride.mlir)包含形状 `4×1`、步长 `[4,0]` 的视图。其 FileCheck 期望把第二维步长改为1。它们的地址公式分别是：

```text
原地址：base + offset + 4*i + 0*j
新地址：base + offset + 4*i + 1*j
有效下标：i=0..3，j=0
```

第二维长度为1，`j` 只能为0，两种表示访问相同位置。转换把一个无效变化的零步长规范化，让后续规则可以使用普通步长表示。

源码 `ReinterpretCastStrideCanonicalizer` 的决定条件是“该维静态大小为1，而且原动态 stride 值可确认为0”。若大小改为2，`j=1` 时两种地址不同，这条规则就不能沿用。这也说明形状、步长和访问范围必须一起参与合法性判断。

## 3. HFusion 按入口选择优化职责

结构化表示可以继续做算子分解、规范化、融合和自动调度。不过，已有 Triton kernel 的块划分与普通图输入携带的信息不同，固定版本在入口处作了区分。

[HFusionPipelines.cpp](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp#L289)的 `buildHFusionPipelines` 先做预处理与规范化；只有 `!enableTritonKernelCompile` 的分支才进入该函数中的算子提取、融合后处理和 `hfusionAutoSchedulePipeline`。Triton kernel 分支则处理 reshape 传播、empty 折叠和末维未对齐的 tensor 规范化，再进入共同后处理。

这个分支可以和前面的工具参数直接对上：Triton-Ascend 指定自己已经提供 kernel，后面的编译器据此选择工作范围。其他层仍然会进行目标分块、存储布局及指令相关处理；具体选择要沿所用入口继续追踪。

进入 HIVM 后，运算开始带有目标含义，例如向量加法 `hivm.hir.vadd`、局部矩阵运算 `hivm.hir.mmadL1`、输入搬运 `hivm.hir.load` 和输出搬运 `hivm.hir.store`。这些操作为存储空间、计算流水线和同步分析提供了依据。

## 4. 存储空间从使用要求反推

一个普通 `memref.alloc` 只给出形状和元素类型时，尚未说明它应放在 GM、UB、L1 还是累加器存储。目标操作对输入和输出提出约束，内存空间推断据此标注底层分配，并传播到视图和控制流参数。

以 `mmadL1` 为例，`inferAndPropagateMemScopeForLocalMatmulLike` 要求 buffer 语义，然后：

1. 从矩阵 A、B、C 的使用值沿 memref 关系追到来源。
2. 将 A、B 的来源分配标为 L1，将 C 的来源分配标为 L0C。
3. 把空间传播到相关视图、循环参数、yield 和结果，保持类型一致。

来源在 [InferHIVMMemScope.cpp](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/Transforms/InferHIVMMemScope.cpp#L295)。其中决定输入、输出空间的代码为：

```cpp
auto l1SpaceAttr =
    AddressSpaceAttr::get(mmadOp->getContext(), hivm::AddressSpace::L1);
auto l0cSpaceAttr =
    AddressSpaceAttr::get(mmadOp->getContext(), hivm::AddressSpace::L0C);
```

上游[空间推断测试](../../../../../examples/triton/results/npu_backend/infer_scope.mlir)的第一个函数把 C 分配在循环外，经 `iter_args` 传给循环内的 `mmadL1`；A、B 在循环内分配：

```mlir
// CHECK: #hivm.address_space<cc>
%alloc = memref.alloc() {alignment = 64 : i64} : memref<128x128xf32>
%0 = scf.for %arg3 = %arg0 to %arg1 step %arg2 iter_args(%arg4 = %alloc) -> (memref<128x128xf32>)  : i32 {
  // CHECK: #hivm.address_space<cbuf>
  %alloc_0 = memref.alloc() : memref<128x128xf16>
  // CHECK: #hivm.address_space<cbuf>
  %alloc_1 = memref.alloc() : memref<128x128xf16>
  %1 = arith.cmpi eq, %arg3, %arg1 : i32
  hivm.hir.mmadL1 ins(%alloc_0, %alloc_1, %1, %c128, %c128, %c128 : memref<128x128xf16>, memref<128x128xf16>, i1, index, index, index) outs(%arg4 : memref<128x128xf32>)
  scf.yield %arg4 : memref<128x128xf32>
```

这些是上游测试的输入与预期标记。`cc` 是此版本 IR 中的 L0C 空间拼写，`cbuf` 对应 L1。C 的空间要求必须穿过 `%arg4` 追到循环外 `%alloc`，否则只有操作处的类型被修改，整条 SSA/视图链会失去一致性。

空间推断决定“该放在哪类存储”。随后内存规划还要决定该空间中的偏移、对齐与复用；布局推断则解决 ND/NZ 等数据排列和必要的格式转换。一个张量的逻辑 shape 保留，并不意味着它在所有存储间都有相同的物理排列。

## 5. 从数据依赖生成流水线事件

NPU 的搬运与向量计算可以由不同流水线执行。文本顺序写着 load、vadd、store 时，编译器还需要建立跨流水线完成关系。

上游[同步测试](../../../../../examples/triton/results/npu_backend/inject_sync.mlir)给出一条 GM→UB、向量加、UB→GM 的路径。以下原文包含输入操作和 `CHECK` 中预期插入的事件：

```mlir
hivm.hir.load ins(%arg0 : memref<16x16x16xf16, #hivm.address_space<gm>>)
              outs(%0 : memref<16x16x16xf16, #hivm.address_space<ub>>)
// CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
// CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
hivm.hir.vadd ins(%0, %4 : memref<16x16x16xf16, #hivm.address_space<ub>>,
              memref<16x16x16xf16, #hivm.address_space<ub>>)
              outs(%0 : memref<16x16x16xf16, #hivm.address_space<ub>>)
// CHECK: hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
// CHECK: hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
hivm.hir.store ins(%0 : memref<16x16x16xf16, #hivm.address_space<ub>>)
               outs(%arg3 : memref<16x16x16xf16, #hivm.address_space<gm>>)
// CHECK: hivm.hir.pipe_barrier[<PIPE_ALL>]
```

这里 `%0` 是位于 UB 的输入/结果缓冲，`%4` 是另一个向量输入。测试重点在同步插入，未初始化 `%4` 的内容用于结构检查。

第一对 `MTE2→V` 事件保证输入搬运结束后才开始向量读取。第二对 `V→MTE3` 事件保证加法结果完成后才搬出。若循环下一轮会覆盖同一 UB，旧 store 的读取完成还必须先于新的 load 写入，这会形成反向的 `MTE3→MTE2` 依赖。

### 5.1 同步分析怎样得到这些事件

[InjectSync.cpp](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/Transforms/InjectSync/InjectSync.cpp)的 `AutoInjectSync` 依次进行：

```text
IRTranslator：收集操作、流水线及存储访问
    → MemoryDependentAnalyzer / SyncAnalyzer：分析存储重叠与依赖，规划同步
    → MoveSyncState：调整可移动的同步位置
    → RemoveRedundantSync：消除已有关系覆盖的冗余同步
    → SyncEventIdAllocation：分配事件 ID
    → SyncCodegen：写入 set_flag / wait_flag 等操作
```

依赖判断要认识视图与别名：两个不同 SSA memref 可以指向同一 UB 地址区间。只有知道实际读写范围，才能保护“写后读”“读后写”和“写后写”。完成关系建立后，优化器又可以移动或合并冗余同步，为不同流水线留下更多重叠机会。

`HIVMPipelines.cpp` 的 `hivmNormSyncPipeline` 根据选项选择 `GraphSyncSolver` 或 `InjectSync`，也提供全屏障路径。上面的测试显式运行 `hivm-inject-sync`，因此其期望事件对应这条分支。

## 6. 为什么存储、布局和同步有执行顺序

[HIVMPipelines.cpp](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp)先在 tensor 表示上做适合该层的处理，再进入 bufferization；后续优化包括空间推断、存储对齐、数据布局、大小推断、多缓冲标记、内存规划和同步。它们之间的主要依赖可以写成：

| 已知信息 | 继续作出的决定 |
|---|---|
| 目标计算单元及输入/输出用途 | 使用 GM、UB、L1 或 L0C 等空间 |
| 空间、shape、stride、硬件对齐要求 | 物理布局、格式转换和分配大小 |
| 生命周期、复用关系、多缓冲槽数 | 空间中的实际偏移与容量 |
| 流水线、读写位置及别名 | 哪些事件保证消费和覆盖顺序 |

例如两个暂存区如果被规划为同一 UB 区域，原本按对象名称看似独立的读写就可能需要保护复用。循环改成双缓冲后，访问对象与事件代数也随槽号改变。同步分析因此需要接到已经足够具体的存储表示。

这也提供了定位优化的方式：消除无用旧值依赖，可以从 tensor 使用关系入手；消除一次片上复制，要核对空间和格式；减少等待，需要核对原依赖是否已经被另一条完成关系覆盖。它们分别需要不同层的信息。

## 7. 源码任务

[阅读入口与核对脚本](../../../../../examples/triton/npu_backend/README.md)保存三个上游测试及其固定来源，`inspect_sources.py` 可以核对版本、适配 Pass 的注册顺序和地址推演。任务不要求先搭建完整 CANN 环境。

1. 在 `legal_stride.mlir` 找到形状 `4×1`、步长 `[4,0]` 的视图，列出 offset=3 时访问的四个地址。将形状改成 `4×2` 后，对照规范化规则说明哪个条件失效。
2. 在 `infer_scope.mlir` 第一个函数中，沿 `mmadL1` 的 C→循环参数→循环初值追到分配。再看下一例的 subview，指出空间传播需要经过哪些对象。
3. 在 `inject_sync.mlir` 的 `test_injcet_sync_loop` 中，标出同一 UB 的上一轮读取和下一轮写入，解释为什么循环外有初始化事件、循环体有等待和发出事件、循环后还要收尾等待。

如果已经有对应版本的 `bishengir-opt`，可按测试首行的命令运行相应 Pass，比较生成事件与 FileCheck。修改上游规则的实践应放到独立工作副本，并同时保留正例、反例和目标数值检查。

## 8. 证据与后续范围

本篇完成固定源码、阶段分支和上游测试预期的对照，并执行九组单位维 stride 地址推演、十八组连续 mask 范围推演以及非单位维反例。正文中的 HIVM 测试是上游输入与预期，未标成此次生成的 Pass 输出。

当前没有构建这两个快照的完整 NPU 工具链，也没有 NPU 执行结果。实际联调需要匹配的 CANN、编译工具与设备；两个源码快照之间的部署兼容性仍需构建和运行确认。后续深入可选择一条存储规划、布局转换、分层归约或同步优化，取得对应 Pass 前后 IR，再把规则修改接到真实设备验证。
