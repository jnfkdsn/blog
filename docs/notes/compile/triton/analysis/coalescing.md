---
order: 20
title: Coalesce：把地址连续性变成访存布局
---

# Coalesce：把地址连续性变成访存布局

Triton 的地址表达式规定每个逻辑元素读哪里，布局规定这个元素由哪个线程处理。两者共同决定一次访存：线程拿着自己负责的地址执行 load，一个 warp 的请求再由硬件合并。**Coalesce 的工作，就是根据地址的连续方向重新分配元素，让线程发出更紧凑的访存请求。**

这个 Pass 位于 TTGIR 阶段。输入已经有 Blocked 等布局，但最初的分工可能没有利用实际的地址关系。Coalesce 从 AxisInfo 取得连续性和对齐信息，为访存操作选择新布局，再重建操作；后续布局优化协调相邻操作的分工，目标 lowering 根据这些布局生成指令。

理解这个过程，需要连起三个决定：**沿哪一维分配相邻线程，每线程连续处理几个元素，以及怎样改写 IR 才能保持原来的计算。** 下面先解释这些决定的依据，再沿一份真实的二维读取程序追到 Pass 输出、PTX/SASS、硬件访存计数和执行时间。布局参数的基本含义可回看 [Blocked 与 Slice](../layouts/blocked_slice.md)，地址事实的来源见 [AxisInfo](./axis_info.md)。

## 1. 合并访存与每线程向量访问

### 1.1 一个 warp 的地址集合

GPU 以一定粒度服务内存请求。当 32 个线程各读一个 `f32` 时，有用数据共 128 字节，但涉及多少个内存区间，取决于这些地址分散到哪里。

以 NVIDIA 计算能力 6.0 及之后设备的 32 字节访问单元为例，假设基址按 32 字节对齐，所有 lane 都参与一次标量加载：

| lane 编号 ℓ 的元素偏移 | 32 个线程读取的元素 | 涉及的 32 字节区间数 |
|---|---|---:|
| `ℓ` | `0, 1, 2, …, 31` | 4 |
| `32*ℓ` | `0, 32, 64, …, 992` | 32 |

第二行每隔 128 字节取一个元素，每个区间只用到其中 4 字节。把相邻地址分配给同一次访问中的线程，能够提高每个访问单元的利用率。[NVIDIA：Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

这里比较的是一次 warp 访问的地址覆盖。实际到显存的流量还会受缓存和其他访问的复用影响。编译器能够直接改变的是地址如何分组、线程怎样发出请求；性能测量再确认这种变化的收益。

### 1.2 每线程连续处理多个元素

线程本身也可以读取一组连续值。例如 lane 0 读元素 `0..3`，lane 1 读 `4..7`，以此类推。满足对齐和掩码条件时，每线程的四个 `f32` 可以合成一次 128 位向量加载。

这与 warp 合并访存关注的层次不同：

| 选择 | 要协调的对象 | 主要作用 |
|---|---|---|
| 相邻线程的分工 | 一个 warp 各 lane 的地址集合 | 使请求覆盖紧凑的内存区间 |
| 每线程连续元素数 | 一个 lane 的局部地址与值 | 给向量加载/存储提供机会，减少访存指令 |

Coalesce 同时考虑这两层。Blocked 编码的 `order` 指定优先分布的维度，`sizePerThread` 给出每线程的基本元素块，`threadsPerWarp` 和 `warpsPerCTA` 再把线程与 warp 铺到各维。选择布局之后，还要由 lowering 检查某一组值能否使用同一条向量指令。

### 1.3 连续访问与布局交接要一起考虑

一个局部选择能减少 load 涉及的内存区间，也可能把读出的值分给了不方便执行后续操作的线程。完整成本包含输入访问、布局交接、计算和输出访问。例如下面的转置读取沿 i 连续，写回沿 j 连续：保留一种布局可以节省交接，分别选择两种布局可以改善两端访问，却需要在中间交换元素。

Coalesce 先利用可证明的地址事实，为访存选择分工；布局传播再协调相邻计算，通信 lowering 决定剩余交接的具体实现。这样的分层让地址分析与计算重写能够分别复用。它也留下了局部选择的边界：小块计算可能对通信更敏感，多消费者可能提出相反要求，每线程份额增大还可能增加寄存器压力。后面的真实转置例子会留下一个跨布局转换，正好把“访存变连续”和“为此支付通信”放在同一条链上观察。

## 2. 一份读取与写入方向不同的输入

设一个 program 处理 `32×32` 个 `f32`。逻辑坐标为 `(i,j)`，输入和输出各有 1024 个元素，基址都保证 16 字节对齐，`valid_cols` 是运行时列边界。计算关系是：

```python
for i in range(32):
    for j in range(32):
        value = X[i + 32*j] if j < valid_cols else 0.0
        Y[32*i + j] = value
```

若把 X、Y 都视为行主序的 `32×32` 矩阵，取 `valid_cols=32` 时，这就是 `Y[i,j]=X[j,i]`。读取时沿 i 连续，写入时沿 j 连续；无效列写入零。

### 2.1 初始布局

输入采用下面的分工：

```mlir
#initial = #ttg.blocked<{
  sizePerThread = [1, 1],
  threadsPerWarp = [1, 32],
  warpsPerCTA = [4, 1],
  order = [1, 0]
}>
```

一个 warp 先覆盖一行的 32 列，四个 warp 覆盖四行。整个 tile 有 32 行，因此这份基本分工还要沿行方向重复八次。对于 warp w、lane ℓ，其逻辑位置可写成：

```text
(i,j) = (w + 4*t, ℓ)，t = 0..7
```

warp 0 的第一次读取是 `(0,0),(0,1),…,(0,31)`，输入元素偏移为 `0,32,…,992`。这正是第 1 节的分散访问。相同分工下，输出偏移却为 `0,1,…,31`，写入方向已经连续。**同一个计算块里的 load 和 store，可以需要不同的布局。**

### 2.2 完整的 Pass 输入

下面就是本次交给 `triton-opt` 的输入。行列索引通过 Slice 编码与二维父布局对应，广播后分别形成每个位置的 i 和 j。`tt.addptr` 的整数偏移按所指向的元素计数，`f32` 的一个元素对应 4 字节。

```mlir
#initial = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #initial}>
#col = #ttg.slice<{dim = 0, parent = #initial}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:89"} {
  tt.func public @copy_tile(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %valid_cols: i32) {
    %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #row>
    %j = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #col>
    %i1 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #row> -> tensor<32x1xi32, #initial>
    %j1 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #col> -> tensor<1x32xi32, #initial>
    %rows = tt.broadcast %i1 : tensor<32x1xi32, #initial> -> tensor<32x32xi32, #initial>
    %cols = tt.broadcast %j1 : tensor<1x32xi32, #initial> -> tensor<32x32xi32, #initial>
    %stride = arith.constant dense<32> : tensor<32x32xi32, #initial>
    %read_col = arith.muli %cols, %stride : tensor<32x32xi32, #initial>
    %read_offset = arith.addi %rows, %read_col : tensor<32x32xi32, #initial>
    %write_row = arith.muli %rows, %stride : tensor<32x32xi32, #initial>
    %write_offset = arith.addi %write_row, %cols : tensor<32x32xi32, #initial>
    %srcs = tt.splat %src : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #initial>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #initial>
    %p = tt.addptr %srcs, %read_offset : tensor<32x32x!tt.ptr<f32>, #initial>, tensor<32x32xi32, #initial>
    %q = tt.addptr %dsts, %write_offset : tensor<32x32x!tt.ptr<f32>, #initial>, tensor<32x32xi32, #initial>
    %limit = tt.splat %valid_cols : i32 -> tensor<32x32xi32, #initial>
    %mask = arith.cmpi slt, %cols, %limit : tensor<32x32xi32, #initial>
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #initial>
    %value = tt.load %p, %mask, %zero : tensor<32x32x!tt.ptr<f32>, #initial>
    tt.store %q, %value : tensor<32x32x!tt.ptr<f32>, #initial>
    tt.return
  }
}
```

其中 `%read_offset` 是 `i+32*j`，`%write_offset` 是 `32*i+j`；`%p` 和 `%q` 保存两组实际指针。`%mask` 与 `%zero` 分别决定是否读取以及无效位置返回什么。load 与 store 都带着 `#initial`，所以它们暂时沿用相同线程分工。

[完整输入文件](../../../../../examples/triton/coalescing/transpose.mlir)可直接修改。接下来只运行 Coalesce，观察它怎样处理这组读写关系。

## 3. 从地址事实推导新布局

### 3.1 Pass 先收集选择，再统一改写

`CoalescePass::runOnOperation` 先建立 `ModuleAxisInfoAnalysis`，遍历访存操作，将每个操作选中的编码存入 `layoutMap`。选择阶段读取原程序；收集结束后再调用 `convertDistributedOpEncoding` 改写。

下面是入口中的两个源码片段：

```cpp
ModuleOp moduleOp = getOperation();
ModuleAxisInfoAnalysis axisInfoAnalysis(moduleOp);
```

```cpp
auto layout =
    buildCoalescedEncoding(axisInfoAnalysis, curr, numWarps,
                           threadsPerWarp, cgaLayout, shapePerCTA);
layoutMap[curr] = layout;
```

`curr` 是当前访存操作。这里传入的 `shapePerCTA` 为 `[32,32]`，`numWarps=4`，`threadsPerWarp=32`。`buildCoalescedEncoding` 要将地址事实和这份工作量变成一个具体的 Blocked 编码。[Coalesce.cpp：入口与改写](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp#L77)

### 3.2 连续性决定优先维度

读取地址为 `X+i+32*j`。固定 j，i 从 0 增加到 31，得到连续 32 个元素；固定 i，相邻 j 的元素偏移相差 32。因此沿两维能保证的连续长度分别为 `[32,1]`。

写入地址为 `Y+32*i+j`，相应事实为 `[1,32]`。源码取得指针的连续性，再按连续长度从大到小排序：

```cpp
auto contiguity = axisInfoAnalysis.getAxisInfo(ptr)->getContiguity();
SmallVector<unsigned> order = getOrderFromContiguity(contiguity);
```

得到的结果为：

| 访存 | 元素偏移 | contiguity | order |
|---|---|---|---|
| load | `i+32*j` | `[32,1]` | `[0,1]`，先沿 i |
| store | `32*i+j` | `[1,32]` | `[1,0]`，先沿 j |

这个判断依赖指针表达式中的步长。两条操作的形状都是 `32×32`，而它们的连续方向相反。[CoalesceUtils.cpp：连续性与排序](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp#L31)

### 3.3 对齐与元素大小决定局部宽度

选好方向后，下一项决定是每线程在该方向连续处理几个元素。对普通 load/store，`getNumElementsPerThread` 综合三项上界：

- **起点对齐**：能否把这一组元素作为对齐的宽访问。
- **连续段长度**：这一组地址中，相邻位置是否真的相差一个元素。
- **访问宽度上限**：当前辅助函数对普通访问采用 128 位上限。

源码中的 `ty` 是指针块类型，`valInfo` 是该指针块的分析事实，`order[0]` 是刚选出的优先轴。核心计算是：

```cpp
unsigned elemNumBits = getElementBitWidth(ty);
unsigned elemNumBytes = std::max(elemNumBits / 8, 1u);
unsigned maxMultipleBytes = valInfo.getDivisibility(order[0]);
unsigned maxMultiple = std::max(maxMultipleBytes / elemNumBytes, 1u);
unsigned maxContig =
    std::min(valInfo.getContiguity(order[0]), shapePerCTA[order[0]]);
unsigned alignment = std::min(maxMultiple, maxContig);
unsigned maxElementsPerThread = getMaxElementsPerThread(op);
unsigned currPerThread = std::min(alignment, maxElementsPerThread);
```

`maxMultipleBytes` 是连续段起点能保证的字节整除性。除以元素字节数以后，才可与连续元素数比较。普通 FP32 访问的 `maxElementsPerThread` 为 `128/32=4`。[Utility.cpp：宽度计算](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L163)

对输入 load，沿 i 的每段起点为 `X+32*j` 个元素。X 保证 16 字节对齐，列间隔为 128 字节，因此各段起点都保留 16 字节的保证：

```text
元素大小              = 4 字节
对齐允许的元素数      = 16 / 4 = 4
连续性允许的元素数    = min(32,32) = 32
普通访问的宽度上限    = 128 / 32 = 4
本次访问的候选宽度    = min(4,32,4) = 4
```

store 沿 j 的计算相同，也得到 4。这是各自访问的初始候选，接下来还会考虑相关访存与每线程工作量。

### 3.4 相关访存怎样协调候选

源码还会查找同一依赖切片中**形状和 order 相同**的其他访存，取得各自候选宽度，并用较大者协调布局：

```cpp
unsigned currPerThread = getNumElementsPerThread(
    opSameOrder, order, axisInfoAnalysis, shapePerCTA);
perThread = std::max(perThread, currPerThread);
```

这样做使相关计算有机会采用一致的线程分工。例如，同一计算链上的 FP16 读取可能允许每线程 8 个元素，FP32 读取只允许一条指令访问 4 个元素。它们可以采用较大的局部元素块，再由较窄的访问分成多条指令执行。布局规定持有关系，具体访问仍受各自的合法宽度约束。

协调候选后，源码限制每线程的基本块不要超过平均工作量：

```cpp
perThread = std::min<int>(perThread, std::max(numElems / numThreads, 1));
```

本例共有 `32*32=1024` 个元素、`4*32=128` 个线程，平均每线程 8 个元素，所以候选宽度 4 得以保留。

对于可能写入 global memory 的操作，源码随后用该操作自身的宽度再次限制候选：

```cpp
if (!dyn_cast<triton::LoadOp>(op)) {
  perThread = std::min<int>(
      perThread,
      getNumElementsPerThread(op, order, axisInfoAnalysis, shapePerCTA));
}
```

如果线程分工沿连续方向跨得很大，而一条 store 只能写出其中一小段，相邻 lane 同一次写出的地址之间就会出现空隙。这个收紧步骤用于避免这样的写入布局；源码注释对 load 则考虑了 L1 缓存对分次读取的帮助。[候选协调与写入限制](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp#L40)

本例的 load 和 store 具有不同 order，因此分别按自己的连续方向选择，双方的候选都为 4。

**混合精度对照：读取协调到 8，写入收紧到 4。** 把访问方向统一，就能观察上述协调过程。[mixed_precision.mlir](../../../../../examples/triton/coalescing/mixed_precision.mlir) 计算 `out[k] = x[k] + float(y[k])`：`x` 和 `out` 是 FP32，`y` 是 FP16，三个数组各有 1024 个元素、基地址均按 16 字节对齐。四个 warp 共同处理这一块，三次访问都使用连续下标 `k`，所以形状相同、`order` 都为 `[0]`。

输入的 `#initial` 是 `sizePerThread=[1]`、`threadsPerWarp=[32]`、`warpsPerCTA=[4]`。`%px/%py/%po` 分别保存 `x+k`、`y+k`、`out+k`；计算体为：

```mlir
%a = tt.load %px : tensor<1024x!tt.ptr<f32>, #initial>
%b = tt.load %py : tensor<1024x!tt.ptr<f16>, #initial>
%wide = arith.extf %b : tensor<1024xf16, #initial> to tensor<1024xf32, #initial>
%sum = arith.addf %a, %wide : tensor<1024xf32, #initial>
tt.store %po, %sum : tensor<1024x!tt.ptr<f32>, #initial>
```

`arith.extf` 将 FP16 值扩展成 FP32，使加法的两侧类型一致。两次读取通过这条计算链连接到写入，属于源码搜索的同一依赖切片。每个访问先根据自己的元素大小取得候选，再按同一套步骤协调：

| 访问 | 自身候选：16 字节 / 元素大小 | 相关访问取 `max` 后 | 平均工作量上限 `1024/128` | 最终 `sizePerThread` |
|---|---|---|---|---|
| FP32 load | 4 | 8 | 8 | `[8]` |
| FP16 load | 8 | 8 | 8 | `[8]` |
| FP32 store | 4 | 8 | 8 | `[4]`，写入按自身候选收紧 |

[真实 Coalesce 输出](../../../../../examples/triton/results/coalescing/mixed_precision/after.mlir)中，相应编码与访存行如下。`%7/%10/%15` 是已经转换到目标布局的指针块，`%16` 是转换到写入布局的加法结果：

```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    %8 = tt.load %7 : tensor<1024x!tt.ptr<f32>, #blocked1>
    %11 = tt.load %10 : tensor<1024x!tt.ptr<f16>, #blocked1>
    tt.store %15, %16 : tensor<1024x!tt.ptr<f32>, #blocked2>
```

FP32 load 从自己的候选 4 扩大到 8，显示了相关读取的协调作用；FP32 store 回到 4，显示了写入端的收紧。这里的 8 是布局中每线程持有的连续元素数；FP32 加载的具体指令仍按第 5 节的宽度约束拆分。

仅保留 `FP16 load → arith.extf → FP32 store` 也能观察到读取 8、写入 4。保留上面的第二个 FP32 load，还能看到一个自身候选较小的读取怎样被协调到 8。这个对照改编自上游 [`load_tensors_two_types`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/test/TritonGPU/coalesce.mlir#L64)。

### 3.5 从四元素基本块到完整线程分工

选出的宽度放到优先轴，其余轴的 `sizePerThread` 为 1：

```cpp
SmallVector<unsigned> sizePerThread(refTensorType.getRank(), 1);
sizePerThread[order[0]] = perThread;
return BlockedEncodingAttr::get(op->getContext(), refTensorType.getShape(),
                                sizePerThread, order, numWarps,
                                threadsPerWarp, cgaLayout);
```

对 load，`sizePerThread=[4,1]`、`order=[0,1]`。Blocked builder 先沿第 0 维分配线程：这一维有 32 个元素，每线程占 4 个，需要 8 个 lane。一个 warp 剩下的 `32/8=4` 个 lane 分组沿第 1 维展开，于是 `threadsPerWarp=[8,4]`。第 0 维已铺满，四个 warp 继续沿第 1 维分布，得到 `warpsPerCTA=[1,4]`。[Blocked builder](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L832)

最终两种访存布局是：

| 参数 | 输入 load | 输出 store |
|---|---|---|
| `sizePerThread` | `[4,1]` | `[1,4]` |
| `threadsPerWarp` | `[8,4]` | `[4,8]` |
| `warpsPerCTA` | `[1,4]` | `[4,1]` |
| `order` | `[0,1]` | `[1,0]` |
| 一份基本 CTA 分布覆盖 | `32×16` | `16×32` |

load 的基本分布覆盖前 16 列，再沿列方向重复一次，覆盖完整的 `32×32`。所以每线程总共持有 8 个元素，分成两组连续四元素；`sizePerThread=[4,1]` 描述的是每组的基本分布。

对 load 的 warp 0，第一组局部位置可以进一步写成：

```text
i = 4*(lane % 8) + r，r = 0..3
j = lane // 8
```

| lane | 四个逻辑位置 | X 中的元素偏移 |
|---:|---|---|
| 0 | `(0..3,0)` | `0..3` |
| 1 | `(4..7,0)` | `4..7` |
| 7 | `(28..31,0)` | `28..31` |
| 8 | `(0..3,1)` | `32..35` |
| 31 | `(28..31,3)` | `124..127` |

这一个 warp 的四元素组共同覆盖连续的 128 个元素，已经把地址方向、每线程宽度和跨线程分工连到一起。接下来要把这份新分工写进 IR。

## 4. Coalesce 怎样重建访存操作

### 4.1 真实的 Pass 前后 IR

原生工具打印时会重新编号，输入中的 `#initial` 在输出中写作 `#blocked`。下面几条定义与输入文件中的对应关系是：`%12` 为读指针 `%p`，`%13` 为写指针 `%q`，`%15` 为 `%mask`，`%cst_0` 为零块。Coalesce 之前，访存部分为：

```mlir
    %16 = tt.load %12, %15, %cst_0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.store %13, %16 : tensor<32x32x!tt.ptr<f32>, #blocked>
```

运行 `--tritongpu-coalesce` 后，输出中出现三种编码：原布局 `#blocked`、读取布局 `#blocked1`、写入布局 `#blocked2`。

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
```

访存部分变为下面这段真实输出。地址表达式和比较仍由前面的 `%12`、`%13`、`%15` 定义，变化集中在它们的线程分布及使用者：

```mlir
    %16 = ttg.convert_layout %12 : tensor<32x32x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %17 = ttg.convert_layout %15 : tensor<32x32xi1, #blocked> -> tensor<32x32xi1, #blocked1>
    %18 = ttg.convert_layout %cst_0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    %19 = tt.load %16, %17, %18 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    %20 = ttg.convert_layout %19 : tensor<32x32xf32, #blocked1> -> tensor<32x32xf32, #blocked>
    %21 = ttg.convert_layout %13 : tensor<32x32x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked2>
    %22 = ttg.convert_layout %20 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked2>
    tt.store %21, %22 : tensor<32x32x!tt.ptr<f32>, #blocked2>
```

沿 `%19` 这一条新 load 看，转换具有明确的作用：

| 值 | 携带的内容 | 为什么需要这个布局 |
|---|---|---|
| `%16` | 输入指针块 | 让采用读取布局的线程取得自己负责的地址 |
| `%17` | mask | 让这些线程同时取得对应逻辑位置的访问条件 |
| `%18` | other，即零块 | 让无效位置的结果也服从读取布局 |
| `%19` | 读取结果 | 采用本次 load 的 `#blocked1` |
| `%20` | 同一组结果换回原布局 | 使旧使用者继续得到原先类型与持有关系 |
| `%21`、`%22` | 输出指针与待写值 | 统一到 store 选中的 `#blocked2` |

例如原布局的 warp 0、lane 1，第一次负责 `(0,1)`；新读取布局的同一 lane 则负责 `(4..7,0)`。当 `valid_cols=1` 时，前者的 mask 为 false，后者四个位置的 mask 为 true。如果只转换指针、保留原 mask，lane 1 就会错误地跳过这些有效读取。

因此转换需要保持同一坐标上的完整对应：**地址、条件、填充值以及结果都要指向同一个逻辑元素。** `convert_layout` 改变持有这个元素的线程位置，元素对应的地址和值的含义保持一致。

完整的[变换前 IR](../../../../../examples/triton/results/coalescing/main/before.mlir)和[变换后 IR](../../../../../examples/triton/results/coalescing/main/after.mlir)保留了上述片段的所有定义。

### 4.2 源码中的操作替换

这些转换由 `convertDistributedOpEncoding` 创建。对普通 tensor 操作数，辅助函数生成新类型并把操作数转换到目标编码：

```cpp
Type newType = getNewType(tensorType, encoding);
newArgs.push_back(triton::gpu::ConvertLayoutOp::create(
    builder, op->getLoc(), newType, operand));
```

操作数处理完后，以原操作名和属性构造新操作，输入换成 `newArgs`，结果类型换成带新编码的 `newTypes`：

```cpp
Operation *newOp = builder.create(op->getLoc(), op->getName().getIdentifier(),
                                  newArgs, newTypes, op->getAttrs());
```

对于 load 的结果，接着建立回到旧结果类型的转换，再替换所有旧 use：

```cpp
for (size_t i = 0; i < op->getNumResults(); i++) {
  Value newResult = newOp->getResult(i);
  if (newTypes[i] != op->getResultTypes()[i]) {
    newResult = triton::gpu::ConvertLayoutOp::create(
        builder, op->getLoc(), op->getResult(i).getType(), newResult);
  }
  op->getResult(i).replaceAllUsesWith(newResult);
}
op->erase();
```

这正好对应 `%19 → %20`：新 load 先产生新布局的值，`%20` 恢复旧结果的类型，让这次局部替换可以独立成立。store 没有返回值，它只需统一指针和值的布局。[Utility.cpp：完整替换函数](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L1219)

至此，一次 Coalesce 的因果关系已经完整：指针表达式提供连续性，连续性决定方向，对齐和工作量限制局部宽度，Blocked builder 分配线程，替换函数把选择落实为合法 IR。

## 5. 改变条件后的布局与指令

### 5.1 已知对齐从 16 字节降到 4 字节

现在只把输入 `%src` 的 `tt.divisibility` 从 16 改为 4，输出指针仍保持 16。这里改变的是编译器可以依赖的保证：运行时输入可能仍然更对齐，但生成代码必须适用于只有 4 字节对齐的合法地址。

连续地址公式依旧为 `i+32*j`，所以 `order=[0,1]` 保持不变。候选宽度变为：

```text
min(4 字节 / 4 字节每元素, 32 个连续元素, 4 元素上限) = 1
```

原生 Pass 得到的新读取布局是：

```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
```

每线程的基本块缩为一个元素，需要 32 个 lane 才能覆盖连续的 32 行。相邻 lane 仍然读取相邻地址，因此 warp 的读取仍然可以很好地合并；变化主要在每线程可用的宽访问。[4 字节保证下的真实输出](../../../../../examples/triton/results/coalescing/weak_alignment/after.mlir)

这说明地址连续性和对齐是两项分别需要满足的条件。仅凭“这一段元素连续”，还不足以选择四元素向量访问。

### 5.2 掩码在后续 lowering 中限制指令宽度

恢复 16 字节保证，再把 mask 从 `j < limit` 改成 `i < limit`。指针表达式、形状和已知对齐完全相同，Coalesce 仍选出 `[4,1]` 的读取基本块。

两种 mask 对局部四元素组却有不同影响。对 `(0..3,0)` 这一组：

- `j < limit` 中四个位置的 j 相同，四个访问条件一致。
- `i < limit` 中 i 为 `0,1,2,3`；例如 `limit=2` 时条件为 `true,true,false,false`。

一次带单个谓词的四元素加载只能整体执行或整体跳过。第二种情况下，lowering 需要把它拆小，才能为各位置执行正确的访问条件。

实际的 NVIDIA load lowering 先计算可用向量宽度，再用 mask 的恒定分组收紧它：

```cpp
unsigned vec = getVectorSize(ptr);
```

```cpp
vec = std::min<size_t>(vec, getMaskAlignment(mask));
```

`getVectorSize` 综合当前布局下的指针连续性与 128 位限制；`getMaskAlignment` 查询同一局部连续组内能保证一致的 mask 数量。第二种 mask 的 `limit` 在编译时未知，必须允许它落在四元素组的任意内部边界，因此这里把 vec 收紧到 1。[LoadStoreOpToLLVM.cpp：向量宽度与 mask](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L94)

### 5.3 三组真实 PTX 对照

对上面三份输入，分别运行 Coalesce、布局转换清理，再从所得 TTGIR 进入 LLVM/NVIDIA 工具链。目标为 `sm_89`，得到：

| 输入条件 | Coalesce 的读取 `sizePerThread` | PTX 中一条加载的宽度 | 函数体内的全局加载指令条数 |
|---|---|---|---:|
| 16 字节保证，`j < limit` | `[4,1]` | `ld.global.v4.b32` | 2 |
| 4 字节保证，`j < limit` | `[1,1]` | `ld.global.b32` | 8 |
| 16 字节保证，`i < limit` | `[4,1]` | `ld.global.b32` | 8 |

第一组的两条加载如下。每条指令为一个线程产生四个 32 位值，两条合起来对应它持有的八个元素：

```ptx
@%p1 ld.global.v4.b32 { %r3, %r5, %r7, %r9 }, [ %rd1 + 0 ];
@%p2 ld.global.v4.b32 { %r11, %r13, %r15, %r17 }, [ %rd2 + 0 ];
```

第三组的前两条加载则是：

```ptx
@%p1 ld.global.b32 { %r3 }, [ %rd1 + 0 ];
@%p2 ld.global.b32 { %r5 }, [ %rd2 + 0 ];
```

`@%p1`、`@%p2` 是相应的执行谓词。标量版本为不同位置保留各自条件；未加载位置的 other 值由周围代码建立。

[主例 PTX](../../../../../examples/triton/results/coalescing/main/kernel.ptx.txt)、[较弱对齐 PTX](../../../../../examples/triton/results/coalescing/weak_alignment/kernel.ptx.txt)与[逐行 mask PTX](../../../../../examples/triton/results/coalescing/mask_rows/kernel.ptx.txt)提供完整上下文。这组结果展示了两次决定的衔接：**Coalesce 选择数据分工，load lowering 再选择在这份分工上可以合法执行的访问指令。**

## 6. 新增布局转换的成本与后续处理

Coalesce 的局部改写产生了六条 `convert_layout`。输入指针、mask、常量以及 load 的结果都经历了转换，而真正希望保留的是合适的读写分工。后续 `RemoveLayoutConversions` 可以传播布局、在目标布局重建地址和常量，并整理结果之间的转换。

对本例执行这个 Pass 后，地址和 mask 直接按读取布局构造，输出地址按写入布局构造。剩下的数据路径如下：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
    %22 = tt.load %18, %21, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
    %23 = ttg.convert_layout %22 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    tt.store %19, %23 : tensor<32x32x!tt.ptr<f32>, #blocked1>
```

六条转换缩为一条：读到的值从适合读取的布局交给适合写入的布局。[清理后的完整 IR](../../../../../examples/triton/results/coalescing/main/cleaned.mlir)

这条转换保留了真实的数据分工差异。以逻辑元素 `(0,1)` 为例，它在读取布局中由 warp 0、lane 8 持有，在写入布局中由 warp 0、lane 0 的局部位置持有；其他元素的来源还可能跨 warp。lowering 必须为这些值安排相应的传递。本次后续离线编译报告了 4096 字节共享内存需求，PTX 中也出现共享内存读写和屏障。

因此收益与成本需要一起看：Coalesce 改善 global 访问的分组并提供宽访问机会，布局差异可能增加片上通信；布局清理尽量移除可避免的转换。完整方案的速度取决于这些工作的总开销。下面把同一份 tile 计算扩展到多个 CTA，实际检查这笔收益与成本。[本次编译记录](../../../../../examples/triton/results/coalescing/report.json)

布局传播、冲突选择与重算的算法在[下一章](./layout_propagation.md)展开。Coalesce 给它的输入已经明确表达了读写操作各自希望的分工。

## 7. 从布局选择追到硬件请求与执行时间

### 7.1 访存成本与观察层次

Coalesce 先改变线程负责的地址，再影响访存指令。程序运行时，warp 的地址被划分成 sector 请求；缓存接住其中一部分，剩下的请求才继续到显存。因而要判断这次优化省了什么，需要沿这条路径分别记账：

| 层次 | 观察量 | 布局可能怎样改变它 |
|---|---|---|
| 机器指令 | 每线程加载几个元素、每 warp 执行几条访存指令 | 宽访问可减少指令与请求数量 |
| L1TEX | load/store 请求数、涉及的 32 B sector 数 | 紧凑的 lane 地址减少同一份数据被分散请求的次数 |
| L2 与 DRAM | L2 读取、未命中及实际显存读取字节数 | 前一级过滤之后，继续检查是否减少了更远处的传输 |
| 整个 kernel | 独立测量的执行时间 | 汇总 global 供数、片上交接、地址计算和同步的成本 |

这里的 sector 计数按请求累加。同一个 32 B 区间如果出现在八条请求中，会被计八次；它可能只在第一次访问时需要从下一层取回。另一方面，一条 128 位向量指令每 lane 取得 16 B，本来就比一条标量指令覆盖更多 sector。比较访问效率时，要同时看**请求数、每次取得的有用数据，以及总 sector 数**。[Nsight Compute 的内存指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)

这提供了一个可迁移的判断办法：先预测优化减少哪一层的工作，再检查该层是否限制当前程序。若大部分数据已在缓存里，减少请求与地址处理可能更突出；若每次都要从显存搬完整输入和输出，显存传输可能继续占据主要时间。布局转换新增的 shared 读写和屏障，也要计入同一个方案的成本。缓存各层怎样处理请求可结合硬件篇[从 warp 请求到 sector、缓存与显存](../../../hardware/gpu/microarch/global_access.md)阅读。

### 7.2 保持计算相同，只改变布局方案

为了让足够多的 CTA 工作，在原来的 `32×32` tile 外增加 program 编号。program `p` 读取第 `p` 块连续的 1024 个 `f32`，独立转置后写回对应输出块：

```text
Y[p, i, j] = X[p, j, i]
源元素偏移 = p*1024 + i + 32*j
目标元素偏移 = p*1024 + 32*i + j
```

这是批量小 tile 转置；每个 tile 内的地址公式与前面完全相同。真实输入 [batched_transpose.mlir](../../../../../examples/triton/coalescing/batched_transpose.mlir)只增加了以下 program 基址计算：

```mlir
    %pid = tt.get_program_id x : i32
    %tile_size = arith.constant 1024 : i32
    %base = arith.muli %pid, %tile_size : i32
    %tile_src = tt.addptr %src, %base : !tt.ptr<f32>, i32
    %tile_dst = tt.addptr %dst, %base : !tt.ptr<f32>, i32
```

后续分别 splat `%tile_src` 和 `%tile_dst`，再加上 tile 内的偏移。比较三种编译方案：

| 名称 | 提交给目标 lowering 的布局 | 相比原方案改变什么 |
|---|---|---|
| `initial` | 第 2 节的初始布局，直接进入目标 lowering | 保留最初的线程分工 |
| `weak_alignment` | 将输入对齐保证改为 4 B，再执行 Coalesce 与布局清理 | 相邻 lane 顺着输入连续方向读取，每 lane 保留标量加载 |
| `coalesced` | 输入保证 16 B，执行 Coalesce 与布局清理 | 连续访问进一步形成每 lane 四个元素的向量加载 |

三组都使用相同的实际对齐地址、相同输入输出形状和 `valid_cols=32`。较弱保证那组只是减少了编译器可用的信息，指针本身没有挪动。三份选定 TTGIR 都从 LLVM lowering 继续编译，完整 TTGIR 优化流水不会再次覆盖这个对照。

RTX 4060 Laptop 上，这三组实际 SASS 和资源报告如下：

| 方案 | 函数内 global load | global store | 布局交接指令 | shared / CTA | 寄存器 / 线程 |
|---|---|---|---|---:|---:|
| `initial` | 8 条 `LDG.E` | 8 条 `STG.E` | 无 shared 中转 | 0 B | 28 |
| `weak_alignment` | 8 条 `LDG.E` | 2 条 `STG.E.128` | 2 条 `STS.128`、2 条 `LDSM.16.M88.4`、1 条屏障 | 4096 B | 26 |
| `coalesced` | 2 条 `LDG.E.128` | 2 条 `STG.E.128` | 8 条 `STS`、8 条 `LDS`、1 条屏障 | 4096 B | 27 |

表中的指令数是函数内的静态条数；一个 CTA 的四个 warp 都会执行相应的路径。例如 `coalesced` 的实际加载是：

```sass
@!P0 LDG.E.128 R4, [R18.64] ;
@!P1 LDG.E.128 R8, [R14.64] ;
```

这两条对应 PTX 中的两组 `ld.global.v4.b32`。load lowering 根据 `getVectorSize` 和 mask 一致性得到局部宽度，再在 `PTXBuilder` 中选择 `.v(nWords).b(width)`；`ptxas` 将本例的向量 PTX 落实为这两条 128 位 SASS。[固定 lowering 的指令构造](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L285)

shared 列取自 `kernel.metadata.shared`，启动时据此申请动态共享内存；寄存器数来自实际 cubin 的资源信息。三组都没有 spill。

三组输出通过完整数值比较。两种新布局的交接方式也变了：`weak_alignment` 的转换能够使用 `ldmatrix` 路径，`coalesced` 使用另一组 shared 读写。`ldmatrix` 在这里搬运并重新分配数据的位模式，算子本身仍是 FP32 转置。因此它们的耗时差异反映整个布局方案的选择，包含 global 指令和片上交换两部分。[三组机器码与编译记录](../../../../../examples/triton/results/coalescing/device/compile.json)

### 7.3 从 lane 地址预测请求与 sector

先按所有位置有效的条件，计算一个 CTA。输入的每个 tile 占 4096 B，共有 128 个不同的 32 B sector。

**初始布局。** warp `w` 的 lane `l` 在第 `t` 条加载中读取 `(i,j)=(w+4t,l)`，其中 `t=0..7`。元素偏移为 `w+4t+32l`。相邻 lane 相隔 128 B，一条 warp 请求覆盖 32 个 sector。四个 warp 各执行八条加载：

```text
加载请求 = 4 × 8 = 32
加载 sector = 4 × 8 × 32 = 1024
```

一个 CTA 只需要 128 个不同 sector，却按请求累计访问了 1024 次。相邻的行读取会重访同一 sector，缓存因此有机会接住大量重复请求。

**连续的标量布局。** `weak_alignment` 的相邻 lane 读取相邻行，即 `i=l`，列号由 warp 和局部位置确定。每条指令的 32 个 `f32` 正好覆盖 4 个 sector。加载仍是四个 warp 各八条：

```text
加载请求 = 4 × 8 = 32
加载 sector = 4 × 8 × 4 = 128
```

**连续的向量布局。** `coalesced` 中，一个 lane 负责连续的四行。一个 warp 的 32 个 lane 每次共读 512 B，覆盖 16 个 sector；每 warp 只需执行两条：

```text
加载请求 = 4 × 2 = 8
加载 sector = 4 × 2 × 16 = 128
```

最后两组的总 sector 相同，向量组把同一份数据集中到更少的请求中。若只比较 `sector/request`，会看到向量组为 16、标量组为 4；把每条指令取得的数据量算进去，两组都充分使用了相应的 sector。

这些推导还能预测总量随 grid 的变化：每增加一个完整 tile，就增加一份相同的请求。配套 CPU 枚举器逐条生成 lane 地址，检查读写各自恰好覆盖 tile 的 1024 个元素，再对照硬件计数。

下面是 2 MiB 输入、512 个 CTA 时的实际计数。两轮结果相同：

| 方案 | load 请求 | load sector | store 请求 | store sector |
|---|---:|---:|---:|---:|
| `initial` | 16,384 | 524,288 | 16,384 | 65,536 |
| `weak_alignment` | 16,384 | 65,536 | 4,096 | 65,536 |
| `coalesced` | 4,096 | 65,536 | 4,096 | 65,536 |

每个数都等于前面的单 CTA 推导乘 512。例如 `coalesced` 的 load sector 是 `128×512=65,536`。扩为 128 MiB 输入、32,768 个 CTA 时，四项计数全部按 tile 数放大 64 倍，仍与地址枚举一致。由此可以定位两项实际变化：连续 lane 分工消除了重复的 sector 覆盖；向量加载又把相同的有效读取合到更少的请求中。

### 7.4 缓存接住了多少请求

同一块 GPU 的 L2 为 32 MiB。选择两种工作集：

- 输入 2 MiB、输出 2 MiB，共 4 MiB；重复调用时，输入可以保留在 L2 中。
- 输入 128 MiB、输出 128 MiB，共 256 MiB；整份工作集超过 L2，需要持续向显存取数。

Nsight Compute 单独采集，先运行十次相同 kernel 准备缓存，再观察下一次。使用 application replay、关闭工具的主动缓存清理，每次重放都重新执行这个准备过程。下面给出两轮观测范围；L2 一列取 `lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum × 32 B`，DRAM 一列取 `dram__bytes_read.sum`：

| 输入 | 方案 | L1 load sector 对应字节数 | L2 读缺失对应字节数 | DRAM 读取 |
|---|---|---:|---:|---:|
| 2 MiB | `initial` | 16 MiB | 0–0.024 MiB | 0.024–0.066 MiB |
| 2 MiB | `weak_alignment` | 2 MiB | 0 MiB | 0–128 B |
| 2 MiB | `coalesced` | 2 MiB | 0–0.048 MiB | 0–0.072 MiB |
| 128 MiB | `initial` | 1024 MiB | 128 MiB | 128.59–130.91 MiB |
| 128 MiB | `weak_alignment` | 128 MiB | 128 MiB | 133.13–134.52 MiB |
| 128 MiB | `coalesced` | 128 MiB | 128–128.17 MiB | 130.39–131.89 MiB |

小工作集最直接：原布局请求了相当于 16 MiB 的 L1 sector，实际送到 L2 的读取约 2 MiB，大部分重复访问已在前一级合并或命中；L2 又接住了几乎全部输入读取。较好的布局仍有意义，因为缓存命中后，原来的请求处理、数据返回和更多访存指令依然需要执行。

大工作集则揭示另一层关系。原布局虽然在 L1 产生 1024 MiB 的 sector 访问，L2 读缺失仍为 128 MiB，与输入大小相同。其余重复读取已经被缓存体系吸收。两种新布局让 L1 的工作紧凑了八倍，但三种实现最终都要取得完整输入，并写出同样大小的结果。

这里的局部性来自批量独立的 `32×32` tile：每块连续输入只有 4 KiB，同一 CTA 的四个 warp 会在相邻的执行时段消费这些 sector 中的元素。原布局的 1024 MiB L1 sector 访问，实际只形成约 137–139 MiB 的 L2 读请求，随后约 128 MiB 在 L2 缺失。整份输入很大，每块数据的复用距离却很短，因此仍能有效利用片上缓存。

换一种地址分布，结果也会改变。若复用前数据已因容量或组冲突被驱逐，重复请求就可能继续传到 L2 和显存；若程序始终只需要每个 sector 中的一个 `f32`，取回的 32 B 中便只有 4 B 有用。前一种情况需要改善访问顺序或局部性，后一种还要检查数据布局与算法能否把有用元素放得更紧凑。Coalesce 调整线程对既定元素的分工，能获得的收益取决于这些地址本身和数据被再次使用的时机。

DRAM 是全芯片计数，本次设备同时承担桌面显示，读数还可能包含其他引擎的流量。因此表中保留原始范围，结合更有针对性的 L1/L2 指标判断变化所在的层次。[计数与两轮原始 CSV](../../../../../examples/triton/results/coalescing/device/counters.json) · [NVIDIA：异步引擎对计数的影响](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#range-and-precision)

### 7.5 把计数变化接回执行时间

计时在退出 profiler 后独立运行。每个规模先交替预热三种方案 0.5 秒，再做七轮轮换计时。CUDA events 包住含 32 次 launch 的 CUDA Graph 重放，时间除以 32，得到平均每次调用的设备时间；图捕获和首次编译在计时之外。重复使用同一对输入输出，因而小工作集保留重访缓存的条件。

完整过程重复两次，每次分别取七轮的中位数：

| 输入 | 方案 | 第一次计时 | 第二次计时 |
|---|---|---:|---:|
| 2 MiB | `initial` | 13.376 μs | 13.344 μs |
| 2 MiB | `weak_alignment` | 3.904 μs | 3.904 μs |
| 2 MiB | `coalesced` | 3.872 μs | 3.840 μs |
| 128 MiB | `initial` | 1.275 ms | 1.238 ms |
| 128 MiB | `weak_alignment` | 1.272 ms | 1.272 ms |
| 128 MiB | `coalesced` | 1.265 ms | 1.250 ms |

小工作集下，两种连续布局都约快 3.4 倍。结合计数，收益落在缓存供数条件下的执行效率：较好的地址分组减少请求处理，较宽的访问减少指令，同时承担各自的 shared 交接。两种优化方案之间的耗时差距很小；选择 128 位 global 加载，并未在这个例子中带来相对标量连续加载的同倍数提速。

回看 §7.2 的 SASS，`coalesced` 把 global load 从八条减为两条，同时用八条 `STS` 加八条 `LDS` 完成布局交接；`weak_alignment` 则用两条 `STS.128` 加两条 `LDSM.16.M88.4`。前者在 global 端少六条指令，在 shared 端多十二条静态指令。这个对照说明为什么要沿完整数据路径计算成本：global 向量化还会改变下一步的交接方式。不同指令的访问宽度、吞吐和依赖不同，这些条数用来定位成本变化；两方案的最终收益由独立计时衡量。

大工作集下，三者都约为 1.24–1.28 ms，两次测量的最快方案还发生了交换。它们的 L2 读缺失与显存读取都接近一份完整输入，输出规模也相同。**Coalesce 明确减少了 L1 的访问工作，但这个工作集下仍要传输整份数据，端到端收益随之收窄。** 要进一步降低这部分成本，需要考虑减少实际数据搬运、与消费者融合等更上层选择。

报告还计算了有用数据吞吐 `（输入字节数+输出字节数）/时间`。它用相同分子比较完成同一份转置的效率。小工作集中的大量请求由缓存服务，因此这个值描述整个任务的吞吐；DRAM 吞吐应另用对应的实际流量和时间分析。

[第一次计时与数值检查](../../../../../examples/triton/results/coalescing/device/measure.json)、[第二次计时](../../../../../examples/triton/results/coalescing/device/measure-repeat.json)保留全部 84 个时间样本，[汇总表](../../../../../examples/triton/results/coalescing/device/observations.csv)把计数与独立计时放在同一行。这个对照把编译选择接到了三个不同结果：紧凑的地址组织减少 sector，向量访问减少请求，缓存和完整数据路径再决定这些变化能换来多少时间收益。

## 8. 运行与少量练习

### 8.1 复现本章的两次 Pass

从 blog 仓库根目录运行；工具位置沿用[版本基线](../guides/version_baseline.md)。下面两条命令分别保存 Coalesce 和布局清理的真实输出：

```bash
mkdir -p examples/triton/runs/coalescing

../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/coalescing/transpose.mlir \
  --tritongpu-coalesce --verify-each \
  -o examples/triton/runs/coalescing/after.mlir

../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/runs/coalescing/after.mlir \
  --tritongpu-remove-layout-conversions --verify-each \
  -o examples/triton/runs/coalescing/cleaned.mlir
```

在第一份结果中找到读取与写入的布局及六条转换；在第二份中沿 load 的结果走到 store，确认仍需交接的布局。

配套 [observe.py](../../../../../examples/triton/coalescing/observe.py)把同样的步骤放在一起，打印前后布局与访存片段，并保存完整文件。使用 GPU 课程 Python 环境加上 `--lower`，还会从清理后的 TTGIR 离线编译到 PTX：

```bash
../artifacts/venvs/inductor-gpu/bin/python \
  examples/triton/coalescing/observe.py \
  --output examples/triton/runs/coalescing --lower
```

输出中的 `before.mlir`、`after.mlir`、`cleaned.mlir`、`kernel.ptx.txt` 分别对应本章已经解释的观察位置。这个步骤执行编译，不需要启动 GPU kernel。

第 3.4 节的混合精度对照使用同一个脚本。下面的命令保存两个 Pass 的输出，读取 `after.mlir` 即可核对两个 load 的 `[8]` 和 store 的 `[4]`：

```bash
python3 examples/triton/coalescing/observe.py \
  --input examples/triton/coalescing/mixed_precision.mlir \
  --output examples/triton/runs/coalescing/mixed_precision
```

### 8.2 两个局部修改

分别从 `transpose.mlir` 复制一个文件到 `examples/triton/runs/coalescing/`，保留参考输入。两题都先写预测，再用同一个观察命令核对：

1. **改变对齐。** 在第一份副本中，只把 `%src` 的 `tt.divisibility` 改成 8。预测 load 的 `order`、`sizePerThread`、`threadsPerWarp` 和最终加载宽度；store 的选择会怎样？沿第 3 节的计算说明依据。
2. **改变读取方向。** 在第二份副本中，把 `%p = tt.addptr %srcs, %read_offset` 改为使用 `%write_offset`，其余内容保持原样。预测 load/store 是否选相同编码、清理后还剩几条转换。再观察加载宽度，结合现有的 `j < valid_cols` 解释结果。

将文件名和输出目录分别替换为自己的副本与新目录：

```bash
../artifacts/venvs/inductor-gpu/bin/python \
  examples/triton/coalescing/observe.py \
  --input examples/triton/runs/coalescing/alignment8.mlir \
  --output examples/triton/runs/coalescing/alignment8-result --lower
```

记录改动前后的编码、相关 load/store，以及 PTX 加载指令。若预测与结果不同，先定位差异出现在方向排序、宽度计算、转换清理还是 mask 限制，再回到对应判断。

### 8.3 复现设备计数与时间

[设备实验说明](../../../../../examples/triton/coalescing/README.md)集中列出环境和采集设置。下面第一条先核对数值、再独立计时；第二条单独运行 Nsight Compute，第三条用 CPU 地址枚举核对采样：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/measure.py \
  --mode measure --output examples/triton/runs/coalescing-device

../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/collect_counters.py \
  --output examples/triton/runs/coalescing-device

python3 examples/triton/coalescing/audit_memory.py \
  --results examples/triton/runs/coalescing-device
```

将前两条命令都加上 `--sizes-mib 8`，先预测三组的 load 请求与 sector 总数，再对照采样。输入和输出合计 16 MiB；结合 L2 缺失与独立时间，说明这一规模的行为更接近哪一组参考结果。

## 9. 实现范围与查阅入口

本文采用 Triton 3.8.0，源码固定到 `c01b6774b1865984607d89d89d3a10833de92037`，目标为 NVIDIA `sm_89`，每个 program 使用一个 CTA、四个 warp。完整输入与三组对照产物在正文就近给出。本次运行验证了单 Pass、后续布局清理和离线目标代码生成；第 3.4 节新增混合精度对照验证到 Coalesce 与布局清理，记录见[混合精度结果](../../../../../examples/triton/results/coalescing/mixed_precision/report.json)。第 7 节的批量 tile 对照另外在 RTX 4060 Laptop 上执行：45 组边界与哨兵检查、两种计时规模完整输出、12 次计数采样和两组独立交替计时。设备版本与采样设置见[设备记录](../../../../../examples/triton/results/coalescing/device/README.md)。原先的单 tile 与混合精度产物保持离线证据范围。

设备计数验证了本例的地址分组和传输层次；各类指令、shared bank 与发射停顿的时间份额尚未分别测量。笔记本 GPU 的运行频率与显示负载会影响小幅性能差异，原始样本保留供复查。

这里展开的是**普通指针块 load/store** 路径。当前 Coalesce 的入口还识别原子操作、异步复制等访存，并对描述符操作采用单独的布局选择；原子宽度也存在目标相关限制。连续性并列时，排序函数保留自己的稳定优先次序。遇到这些分支时，沿相应操作的分析与 lowering 契约继续核对。源码摘录保留关键计算与判断，省去了中间的调试输出。

| 要查的决定 | 固定源码 |
|---|---|
| 识别访存、建立分析、保存并执行布局选择 | [CoalescePass::runOnOperation](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp#L77) |
| 连续方向、相关访问、每线程工作量与写入限制 | [buildCoalescedEncoding](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp#L17) |
| 对齐与局部宽度 | [getNumElementsPerThread](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L178) |
| 用形状和 order 分配 lane/warp | [BlockedEncodingAttr builder](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L832) |
| 操作数、结果类型与 use 的替换 | [convertDistributedOpEncoding](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L1219) |
| 向量加载的指针与 mask 约束 | [LoadStoreOpToLLVM](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L94) |
| 更多形状、混合类型及相关访存的测试 | [上游 coalesce.mlir](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/test/TritonGPU/coalesce.mlir) |
