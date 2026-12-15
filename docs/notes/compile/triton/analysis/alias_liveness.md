---
order: 40
title: 存储别名、访问区域与生命周期
---

# 存储别名、访问区域与生命周期

一个 CTA 内，多个线程通过 shared memory 交换数据。编译器既要安排有限的片上空间，也要让读取发生在正确的写入之后。这两件事首先需要回答三个问题：**一个引用来自哪次分配，当前操作访问其中哪一部分，这份存储还要用到什么时候。**

`memdesc` 是描述 shared 存储的 SSA 值。创建视图、选择引用会产生新的 `memdesc`，底层数据仍可能属于原来的分配。分析沿这些引用找到实际存储，再把每次使用算回原分配：仍要读取的数据继续保留，使用结束后的空间可以交给另一份临时数据。

这条信息链是：

```text
local_alloc 建立存储
    ↓
视图、select、循环传递 memdesc
    ↓
追踪可能来自哪些分配
    ├─ 把相关引用的使用合并 → 活跃区间 → 地址复用
    └─ 结合当前切片和已分配地址 → 访问重叠 → 同步判断
```

## 1. 分配来源：一个引用可能指向谁

把每个引用 v 的可能分配来源写为集合 A(v)。分析维护的是一种“可能发生”的关系：实际执行选中的来源必须包含在集合里。视图沿用来源，条件选择取两侧并集，循环入口合并初值与回边。集合较大时，后续会多保留存储或同步；遗漏一个真实来源则可能造成过早复用。

在已识别的分配集合上，这些传播只增加候选。一个函数内分配点有限，反复汇合最终会稳定。它丢掉了某些路径相关性：例如两份 select 结果总是分别选 A/B 的相反一侧，单独的 `{A,B}` 集合没有保存这种互斥关系。更精细的关系分析能够减少保守性，也需要维护更多条件。下面先用独立来源集合看清实际实现，再用访问区域补充空间信息。

### 1.1 分配、视图与选择

`ttg.local_alloc` 建立 shared buffer；带初始 tensor 时，还把 tensor 的值写入其中。`ttg.memdesc_trans` 调整视图的逻辑维度与布局。之后通过转置视图读取，访问的是原 buffer 中对应位置的数据。

下面是 [origins.mlir](../../../../../examples/triton/alias_liveness/origins.mlir) 的函数体。`#shared` 按行连续，`#sharedT` 交换连续维度；两者都没有 swizzle。`#reg` 是线程持有输入和输出 tensor 的 Blocked 布局。

```mlir
%a = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
%b = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
%p = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
%r = arith.select %cond, %p, %b : !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable>
%v = ttg.local_load %r : !ttg.memdesc<32x32xf32, #sharedT, #smem, mutable> -> tensor<32x32xf32, #reg>
```

`%a` 和 `%b` 各有一份存储。虽然写入了相同的 `%x`，两次分配使用不同布局；`%p[i,j]` 对应 `%a[j,i]`，`%b[i,j]` 对应写入的 `%x[i,j]`。运行时 `%cond` 决定 `%r` 选哪一个引用。

分析记录的是**可能来源集合**：

| 引用 | 来源 | 理由 |
|---|---|---|
| `%a` | `{a}` | 建立新 buffer |
| `%b` | `{b}` | 建立另一 buffer |
| `%p` | `{a}` | 视图继承原分配 |
| `%r` | `{a,b}` | 运行时可能选择任一侧 |

原生 `test-print-alias` 输出如下。printer 把这四个值依次命名为 `%0` 到 `%3`；箭头右边列出它追踪到的 `local_alloc` 结果。

```text
%0 -> %0
%1 -> %1
%2 -> %0
%3 -> %0,%1
```

因此，`local_load %r` 会成为 A、B 两份存储的潜在使用者。分配器要同时保留两种运行路径需要的数据。

### 1.2 来源集合的传播规则

[SharedMemoryAliasAnalysis::visitOperation](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Alias.cpp#L23) 对三类操作的处理直接对应上表：

```cpp
if (isa<triton::gpu::LocalAllocOp>(op)) {
  aliasInfo.insert(result);
  pessimistic = false;
} else if (op->hasTrait<OpTrait::MemDescViewTrait>()) {
  aliasInfo = AliasInfo(operands[0]->getValue());
  pessimistic = false;
} else if (isa<arith::SelectOp>(op)) {
  aliasInfo =
      AliasInfo::join(operands[1]->getValue(), operands[2]->getValue());
  pessimistic = false;
```

`insert(result)` 把分配自己作为来源；视图复制输入的分析状态；`join` 把 select 两侧的集合取并集。这里加入集合的是编译器里的 SSA 值，运行程序没有为这张来源表额外分配 GPU 内存。

控制流也会汇合来源。例如循环的两个入口引用最初分别是 A、B，循环体每次交换它们，那么循环输出可能来自 A，也可能来自 B。数据流求解器沿循环边继续传播，直到各个集合不再变化。集合扩大后，相关存储的潜在使用范围也随之扩大。

## 2. 访问区域：同一个来源中的两块数据

来源相同之后，还可以进一步判断本次操作访问哪里。

把 A 设为 `64×64` 的 FP32 shared buffer，P 取前 32 行，Q 取后 32 行。它们的来源都是 A，行区间分别为 `[0,32)` 和 `[32,64)`。同一个地址不会同时属于这两个切片。

[regions.mlir](../../../../../examples/triton/alias_liveness/regions.mlir) 使用两条真实的视图操作：

```mlir
%p = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
%q = ttg.memdesc_subslice %a [32, 0] : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
```

结果类型中的 `32x64` 是视图形状，末尾的 `64x64` 保留底层分配形状。这样，第二个切片的起始行及原来的行跨度都有依据。别名输出仍是：

```text
%0 -> %0
%1 -> %0
%2 -> %0
```

### 2.1 同步分析的重叠判断

[Membar.cpp 的 AllocationSlice](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Membar.cpp#L14) 把一次访问关联到分配区间；对能够识别的直接 `memdesc_subslice`，还保存切片的偏移、形状和布局。

两个访问的底层地址区间已经分离时，可以立即判为不相交。若底层区间重叠，而两侧都有可用的切片信息及相同 encoding，就继续按维度比较：

```cpp
for (size_t i = 0; i < subsliceOffsets.size(); ++i) {
  int64_t startA = subsliceOffsets[i];
  int64_t endA = startA + shapeA[i];
  int64_t startB = other.subsliceOffsets[i];
  int64_t endB = startB + shapeB[i];

  // Is A completely before B? Is B completely before A? If so, disjoint
  if (endA <= startB || endB <= startA)
    return false;
}
```

P 的行区间结束于 32，Q 开始于 32，所以第一维就满足 `endA <= startB`。边界 32 属于后一个半开区间，两个区间恰好相邻。

实验让两个线程布局先后向 P、Q 写入。原生同步分析保留两次 store，之间有 **0 条** `ttg.barrier local`。把 Q 的偏移改为 `[0,0]` 后，两次写入覆盖相同区域，而且负责写入的线程发生变化，工具在两条 store 之间加入 **1 条** `ttg.barrier local`。来源集合在这两组中完全相同，改变结论的是访问区域。

### 2.2 分配后的字节区域

另一项分析 [BufferRegionAnalysis](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/BufferRegion.cpp) 在已经具有 `allocation.offset` 的 IR 上工作，供 ConSan 等检查使用。它记录 `baseOffset` 和 `length`，单位是字节。同步分析上面的多维切片判断由 `AllocationSlice` 完成。

本例布局按行连续，A 被分配到字节偏移 0，因此：

- P：从 `0×64×4=0` 开始，占 `32×64×4=8192` 字节。
- Q：从 `32×64×4=8192` 开始，同样占 8192 字节。

经过原生 shared 分配后，`test-print-buffer-region` 对两次 store 的输出是：

```text
Buffers: [0, 8192]
Buffers: [8192, 8192]
```

每对数字表示 **[起始偏移, 长度]**。于是 Q 对应的半开地址区间是 `[8192,16384)`。对于带 swizzle 的布局，切片字节偏移要经布局映射求出；计算不能直接沿用这份行连续公式。

这三项信息各有用处：来源集合把视图接回分配，多维切片帮助识别不相交访问，字节区域把访问接到已经安排好的物理地址。

## 3. 生命周期：视图的最后使用算到原分配上

存储复用最容易遗漏的地方，是原引用已经没有后续使用，它的视图却还要读取。

[lifetime.mlir](../../../../../examples/triton/alias_liveness/lifetime.mlir) 中，A 是 `16×32` 的 FP32 buffer，共 2048 字节；P 是其 `32×16` 转置视图。B 是随后建立的另一份 `16×32` buffer。两个函数仅交换“读取 P”和“建立 B”的顺序：

| 执行位置 | `early` | `late` |
|---|---|---|
| 1 | 建立 A 并写入 x | 建立 A 并写入 x |
| 2 | 建立 P，引用 A | 建立 P，引用 A |
| 3 | 从 P 读取，得到 tensor u | 建立 B 并写入 x |
| 4 | 建立 B 并写入 x | 从 P 读取，得到 tensor u |
| 5 | 从 B 读取，得到 tensor v | 从 B 读取，得到 tensor v |
| 6 | 返回 u、v | 返回 u、v |

`early` 的读取已经把 A 的数据取到线程持有的 tensor `%u` 中。之后返回 `%u` 使用的是读出的值，A 的 shared 空间可以交给 B。

`late` 建立 B 时，P 还要读取 A。两份存储在这段时间必须共存。A 本名只用于创建 P，如果分析只检查 `%a` 的直接 uses，就会错误地认为 A 在第 2 步之后已经结束。

原生分配分析输出如下，视图没有另占一份 buffer：

```text
early
offset = 0, size = 2048
offset = 0, size = 2048
size = 2048
late
offset = 0, size = 2048
offset = 2048, size = 2048
size = 4096
```

这组变化连接了分析与实际成本：把 P 的读取推迟到 B 建立之后，A、B 的活跃时间发生重叠，shared 总需求由 2048 变为 4096 字节。具体地址如何选出，留到[片上空间分配与复用](../memory/allocation.md)展开。

## 4. 活跃区间怎样得到

### 4.1 给操作编号，找到引用的使用范围

[Allocation.cpp 的 resolveLiveness](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Allocation.cpp#L397) 先按后序遍历给操作编号，再用 MLIR `Liveness` 找出每个值对应的活跃操作，将最小编号与“最大编号加一”组成半开区间。

后序编号使 region 内的操作早于它的父操作。例如一个外层 memdesc 被循环体读取，循环结束的编号会包住内部使用，区间可以包含这段循环内的访问。编号表达编译器分析中的位置，并不是 GPU 时钟周期。

### 4.2 合并分配与所有别名的区间

分配器先计算 `local_alloc` 结果本身的区间，再沿来源集合找到每个视图、选择结果对应的 buffer。随后执行：

```cpp
for (const auto &[value, buffers] : allocation->aliasBuffer) {
  auto range = getLiveness(value);
  for (auto *buffer : buffers) {
    auto minId = range.start();
    auto maxId = range.end();
    if (bufferRange.count(buffer)) {
      // Extend the allocated buffer's range
      minId = std::min(minId, bufferRange[buffer].start());
      maxId = std::max(maxId, bufferRange[buffer].end());
    }
    bufferRange[buffer] = Interval(minId, maxId);
  }
}
```

在 `late` 中，`value=P` 的区间延伸到 `local_load P`；`buffers` 包含 A，于是 A 的结束位置被延长。对于第一节的 `select` 结果 R，`buffers` 同时包含 A、B，R 的使用区间会并入两者。

取最早起点、最晚终点得到的是一个连续包围区间。若控制流里只有部分路径实际使用某块存储，这种表示仍可能覆盖中间没有访问的时段。分析保留这部分空间，换取一个便于后续分配使用的统一区间。

## 5. 观察与修改

三个完整输入和观察脚本在[实验目录](../../../../../examples/triton/alias_liveness/README.md)，选定输出见[report.json](../../../../../examples/triton/results/alias_liveness/report.json)。以下命令在 blog 根目录执行，调用构建指南中的原生测试 Pass：

```bash
python3 examples/triton/alias_liveness/observe.py
```

1. 在 `origins.mlir` 中将 select 两侧都改为 `%p`。预测 `%r` 的来源集合，再查看 `origins.txt`。继续将 `lifetime.mlir` 的 `late` 中 `%u` 的读取移到 `%b` 分配之前，预测并核对 shared 总量。
2. 在 `regions.mlir` 中将 `%q` 的偏移从 `[32,0]` 改为 `[0,0]`。对照 `regions_alias.txt`、`regions.txt` 和 `regions_barriers.mlir`，指出保持的事实与发生变化的决定。

修改后的三份文件放在独立目录，通过 `--inputs` 指定；`--out` 将结果保存在另一个目录。

## 6. 分析边界与后续衔接

以上对应 Triton 3.8.0 的 shared memdesc 路径。`Alias.cpp` 的来源集合由数据流分析提供；同文件的通用 `alias()` 接口仍返回 `MayAlias`。任意全局指针的关系需要另外的地址和语义信息。

`AllocationSlice` 精化切片的前提包括可识别的直接 subslice、匹配的分配形状与布局。引用经过控制流传递而失去这些信息时，同步分析按可能重叠处理。第二节实验只检查静态分析和插入的 IR，没有 GPU 启动与性能测量。

异步搬运和矩阵指令会使“发出操作”与“访问完成”分离。编译器还要用 wait、barrier 等协议保护实际完成时刻。接下来先看[分配器怎样安排地址](../memory/allocation.md)，再看[同步分析怎样使用这些地址和依赖](./synchronization.md)。
