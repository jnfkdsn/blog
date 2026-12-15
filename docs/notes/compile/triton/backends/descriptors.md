---
order: 10
title: Tensor Descriptor 与异步块搬运
---

# Tensor Descriptor 与异步块搬运

普通 `tl.load` 接收一块指针：程序先为每个元素计算地址，再由线程发出访问。矩阵计算经常反复读取规则的二维 tile，张量的基址、整体形状和步长在多次访问之间保持不变。

**Tensor Descriptor 把这组张量信息集中保存，每次访问只给出 tile 起点。** 上层表达“从张量的哪个坐标取得一块数据”，后端选择如何实现。普通路径将它展开为指针、mask 和 load；TMA 路径使用张量搬运指令，将数据写入约定的 shared 布局，并通过完成事件交给消费者。

这条机制把三个问题连在一起：逻辑张量怎样定位元素，硬件怎样在片上安放 tile，以及计算线程何时可以读取它。

## 1. 描述符定义的是张量访问

指针块把每个元素的地址和有效条件交给普通 load/store；描述符保留整块访问的结构，让后端集中处理寻址、边界和片上排列。在支持 TMA 的 NVIDIA 路径上，张量搬运硬件可以据此生成地址、处理规定的越界填充，并写入选定的 shared swizzle；其他路径仍可展开成普通访问。

这种表达用访问约束换取更集中的搬运：基址和前导字节步长要满足对齐要求，块形状与布局也要能由目标支持。描述符本身还需要编码和准备，修改张量信息时需要更新对应状态。重复访问同一个规则张量时，这些准备能够被多次搬运复用；很小或不规则的访问则需要权衡准备、异步交接与实际搬运的收益。下面先固定 shape 和 stride，看清这份结构究竟描述了哪些地址。

### 1.1 整体形状、步长与块形状

设 FP16 张量逻辑形状为 `[35,65]`，物理行步长为 80 个元素，最后一维连续。元素地址为：

$$
address(i,j)=base+2(80i+j)\quad\text{字节}.
$$

每行后面的 15 个物理位置属于存储间隔；它们没有因此变成逻辑列。

读取 32×32 tile 的完整 DSL 操作是：

```python
    desc=tl.make_tensor_descriptor(x,[M,N],[SX,LAST],[32,BN],padding_option=PAD)
    values=desc.load([ROW,COL])
```

当前参数 `M=35、N=65、SX=80、LAST=1、BN=32、PAD='zero'`。desc 保存整体 shape、stride、元素类型和 block shape，load 提供起点 ROW/COL。返回值仍是逻辑的 32×32 块。

[官方接口契约](https://triton-lang.org/main/python-api/generated/triton.language.make_tensor_descriptor.html)要求基址 16 B 对齐，前导 stride 对应的字节数为 16 B 的倍数，最后一维连续。当前行步长为 160 B，满足这项约束。TMA 使用的块、坐标及数据类型还需满足对应硬件路径要求。

### 1.2 边界由逻辑 shape 决定

从 `(ROW,COL)=(32,64)` 读取时，块内 `(u,v)` 对应全局 `(32+u,64+v)`。有效位置只有：

```text
块内 (0,0) → x[32,64]
块内 (1,0) → x[33,64]
块内 (2,0) → x[34,64]
其余 1021 个位置 → padding
```

`padding_option='zero'` 时其余位置为零，`'nan'` 时为 NaN。即使物理行还留有空隙，`v=1` 对应逻辑列 65，已经越界。

store 的边界含义是只更新有效的逻辑位置。实验把 32×32 输入块写到同一起点，实际更新这三个位置；行尾存储间隔和外围保护区保持原值。

### 1.3 前端把访问保留成独立 IR

[前端原生输出](../../../../../examples/triton/results/descriptors/sm90_load/frontend.mlir)包含 `tt.make_tensor_descriptor` 和 `tt.descriptor_load`。完成基本整理后，关键关系仍是 descriptor → 坐标访问 → 返回 tensor。

这使后端仍能识别一次二维 tile 访问。若提前只剩上千个独立地址，后端需要重新恢复它们的结构，才能决定是否适合张量搬运。

## 2. 普通路径：展开地址、边界与填充值

### 2.1 目标分流发生在 TTIR 阶段

固定 [`make_ttir`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L243)在 NVIDIA capability 小于 90 时执行：

```python
        if capability // 10 < 9:
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
```

因此同一块程序编译到 sm_89 时，描述符访问会展开为普通访问；sm_90/sm_100 则保留到后面的布局选择与 TMA lowering。

### 2.2 一维坐标组合成二维指针块

[`getExpandedOffsetWithRange`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/RewriteTensorDescriptorToPointer.cpp#L97)为每维建立“起点+range”，再 expand 到可广播形状。`generatePtrFromOffsetRanges` 将它们乘以各维 stride，累加到 base。

[实际展开 IR](../../../../../examples/triton/results/descriptors/sm89_load/expanded.mlir)中的地址部分是：

```mlir
    %7 = arith.muli %3, %cst_3 : tensor<32x1xi64>
    %8 = tt.broadcast %7 : tensor<32x1xi64> -> tensor<32x32xi64>
    %9 = tt.addptr %6, %8 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
    %10 = tt.broadcast %5 : tensor<1x32xi64> -> tensor<32x32xi64>
    %11 = tt.addptr %9, %10 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
```

`%3` 为行坐标 `32+u`，`%cst_3` 为行步长 80，`%5` 为列坐标 `64+v`，`%6` 为广播后的 base。两个 addptr 依次加入行、列的元素偏移，得到 `base+(32+u)*80+(64+v)`。

### 2.3 Mask 同时检查上下界

该 Pass 对每维形成 `0≤coordinate<shape`，再广播相与。最终读取：

```mlir
    %20 = arith.andi %15, %19 : tensor<32x32xi1>
    %21 = tt.load %11, %20, %cst_6 : tensor<32x32x!tt.ptr<f16>>
```

`%15/%19` 分别是行、列有效性，`%cst_6` 是零填充值。NaN 模式则选择 NaN 常量作为未访问位置的结果。

这样，后面的 Coalesce、布局消除和 LoadStore lowering 接收普通指针块，可以继续使用已经学过的连续性、对齐和 mask 分析。实际 sm_89 产物不需要内部 global scratch，也没有 TMA 的 shared 接收缓冲。

## 3. TMA 路径：先约定 Shared 布局

### 3.1 Tensor 的线程布局与 Descriptor 编码

TTGIR 中同时存在两种布局：

- 返回 tensor 的 Blocked encoding：逻辑值由哪些线程和寄存器槽持有。
- Descriptor 的 shared encoding：TMA 将 tile 写入片上后，各逻辑位置对应哪个 shared 地址。

消费者从 shared 读到自己的线程局部值时，两种映射必须保持元素对应。若后续消费者是矩阵指令，shared 布局还要满足矩阵描述符契约。

[`OptimizeDescriptorEncoding`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonNvidiaGPU/Transforms/OptimizeDescriptorEncoding.cpp)通过通用布局传播分析收集使用者需求，尝试保留兼容的 shared encoding；需求冲突或缺少合适候选时，按 shape/order/type 构造默认布局。NVIDIA 的兼容判断接受非转置的 `NVMMASharedEncoding`，也会检查某些 SharedLinear 编码是否等价。

### 3.2 当前 32×32 FP16 Tile 的实际选择

[编码 Pass 后](../../../../../examples/triton/results/descriptors/sm90_load/encoded.mlir)得到：

```mlir
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
```

每行连续 32 个 FP16，占 64 B；当前布局选择 64 B swizzle。随后 descriptor 类型变为 `!tt.tensordesc<32x32xf16,#shared>`。访问结果仍是带 Blocked encoding 的 tensor，中间会通过 shared local load 把值交给计算线程。

这一步改变的是搬运结果在片上的排列。源张量仍按 `[80,1]` 的元素步长寻址，逻辑访问范围也仍是 35×65。

## 4. TMA Load：描述符、搬运、完成与消费

### 4.1 设备端 Descriptor 成为 128 B 对象

`tl.make_tensor_descriptor` 这条设备构造路径在 [`TMACreateDescLowering`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonNvidiaGPU/Transforms/TMALowering.cpp#L165)申请 128 B、128 B 对齐的 global scratch，再写入 Tensor Map 字段。

实际 [TMA IR](../../../../../examples/triton/results/descriptors/sm90_load/tma.mlir)开头为：

```mlir
    %0 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
    ttng.tensormap_create %0, %arg0, [%c32_i32, %c32_i32], [%c65_i32, %c35_i32], [%c160_i64], [%c1_i32, %c1_i32] {elem_type = 6 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<f16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    ttng.tensormap_fenceproxy_acquire %0 : !tt.ptr<i8>
```

字段里出现的 `[65,35]` 与源 shape 的顺序相反，来自目标 Tensor Map 的维度约定；行 stride 已从 80 个 FP16 换成 160 B。`fill_mode=0` 对应零填充，`swizzle_mode=2` 对应当前 64 B swizzle。它们与前面的逻辑 descriptor/布局选择相互一致。

构造后还要建立 descriptor 写入与 TMA 使用之间的 proxy 可见性关系。内部 scratch 的启动分配沿用上一章：当前 kernel 元数据记录每 CTA 128 B，launcher 根据网格申请并传入隐藏基址。

### 4.2 Load 被展开为完成协议

`lowerTMALoad` 先准备 tile 缓冲与 64 位 barrier，再生成以下实际操作：

```mlir
    %2 = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %3 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %3, 2048, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %1[%c32_i32, %c64_i32] %2, %3, %true : !tt.tensordesc<32x32xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    ttng.wait_barrier %3, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %4 = ttg.local_load %2 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
```

可以沿三个对象读取这段代码：

1. `%2` 是数据目的地，能容纳完整 32×32 FP16 tile。
2. `%3` 是完成状态。初始化 arrival count=1，随后 expect 操作登记本次传输量并参与到达协议。
3. `%4` 是计算线程实际取得的值。它位于 wait 之后，等待本轮 phase=0 完成后才读取 shared。

编译器按 `32*32*2=2048` 计算 expected bytes。虽然当前访问只从逻辑张量取得三个有效元素，目标 tile 的其余位置也由 padding 规则定义；完成协议使用的是该 tile 的传输字节数。

### 4.3 目标指令对应哪些工作

sm_90a 的[实际 PTX](../../../../../examples/triton/results/descriptors/sm90_load/kernel.ptx)包含：

```ptx
@%p4 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r7], [%rd5, {%r8, %r2}], [%r6];
```

`%rd5` 是 Tensor Map 地址，两个坐标给出访问起点，`%r7` 是 shared 目的地址，`%r6` 是完成 barrier。少量发起线程提交请求，搬运与等待协议随后负责让消费者看到完整 tile。

等待使用 `mbarrier.try_wait.parity`，循环检测对应 phase。普通线程之后从 shared 读取返回值。[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-tensor)定义了 tensor copy 与完成事件的联系；这里的 IR 把目标协议显式保留下来供后续流水安排。

## 5. TMA Store：写好 Shared，再等待搬运使用结束

store 方向中，值先在计算线程的寄存器里。`lowerTMAStore` 将它们写到适合 TMA 的 shared 布局，执行 async proxy fence，再发出 shared→global 搬运。

[实际 store TTGIR](../../../../../examples/triton/results/descriptors/sm90_store/ttgir.mlir)的末尾是：

```mlir
    ttng.fence_async_shared {bCluster = false}
    ttng.async_tma_copy_local_to_global %13[%c32_i32, %c64_i32] %11 : !tt.tensordesc<32x32xf16, #shared>, !ttg.memdesc<32x32xf16, #shared, #smem>
    ttng.async_tma_store_wait {pendings = 0 : i32}
```

`%11` 是已经写入值的 shared tile，`%13` 是输出 descriptor。对应 PTX 使用 `cp.async.bulk.tensor...global.shared...bulk_group`、commit/wait group。等待约束缓冲复用和操作完成；它与输入路径等待 mbarrier 后取得数据承担不同方向的交接。

多缓冲循环中还要追踪两种时点：输入何时已到达，以及消费者何时已用完某个槽。第 t+2 轮覆写双缓冲槽之前，需要上一轮对同一槽的使用已经结束。Descriptor 负责访问形状，流水与同步负责这些时间关系。

## 6. 同一访问的两种实际实现

| 目标与操作 | shared/CTA | global scratch/CTA | 访问实现 |
|---|---:|---:|---|
| sm_89 load/store | 0 | 0 | 展开的指针、mask、global load/store |
| sm_90a / sm_100a load | 2056 B | 128 B | TMA→2048 B tile、8 B barrier、local load |
| sm_90a / sm_100a store | 2176 B | 128 B | shared tile→TMA store，含 descriptor 构造暂存 |

完整后端还会安排内部临时空间的复用。store 的 TTGIR 先将源值保存在 shared，之后构造 descriptor，这两项生命期在当前代码中重叠；因此该路径的资源量与 load 有区别。

TMA 让规则块的地址/搬运更多由硬件接口承担，同时带来 descriptor、shared 和同步成本。块过小、复用不足或构造过于频繁时，需要比较这些额外工作；仅看到专用指令还不足以量化收益，设备测量要包含完整路径。

## 7. 观察与局部练习

从工作区根目录、课程 Python 环境运行；`--check` 仅在本机执行 sm_89 路径：

```bash
python blog/examples/triton/descriptors/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

[报告](../../../../../examples/triton/results/descriptors/report.json)保存六种目标/方向编译结果、前端错误和本机数值检查；[实验说明](../../../../../examples/triton/descriptors/README.md)说明各个 Pass 检查点。

1. 将 BN 从 32 改为 16，先预测 contiguous tile 字节宽度、expected bytes 与角落访问的有效元素数，再运行 `--bn 16 --out .../runs/desc16`，对照 shared encoding、TMA IR 和输出。
2. 保持 `[35,65]`，把物理行步长从 80 改为 96。在 `source_for` 的主例与 GPU 检查输入中同步修改，预测 `(32,64)` 的地址、有效位置与 padding 是否变化，再核对展开 IR。
3. 纯推演：当前输入 load 后立即 wait。若把它放入双缓冲循环，画出发起 t+1、消费 t、允许覆盖 t-1 三个事件，分别注明数据到达和槽位空闲由谁保证。

## 8. 约束与验证范围

固定版本前端实际拒绝了 FP16 的 BN=4（连续块不足16 B）与 last stride=2。部分基址/运行时步长条件仍由调用方保证，编译接受并不能替代输入契约。

sm_89 完成零/NaN padding、部分越界、完全越界与 store 保护区的设备检查；sm_90a/sm_100a 完成原生 Pass、LLVM/PTX 与 cubin 离线生成，未在对应设备执行或计时。设备端构造 descriptor 是当前示例采用的路径，宿主预先准备 Tensor Map 的接口还可以把构造成本移到启动侧。
