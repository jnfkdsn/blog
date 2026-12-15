---
order: 10
title: 片上空间分配与复用
---

# 片上空间分配与复用

一个 kernel 可能同时需要矩阵输入块、归约临时区和布局转换中转区。这些数据都放在 CTA 的 shared memory 中，但它们开始使用和结束使用的时刻不同。**空间分配要决定每份数据放在哪里，哪些地址可以轮流使用，以及整个 CTA 至少要预留多大空间。**

[Shared 布局](../layouts/shared.md)决定一个对象内部的元素位置，分配器决定多个对象之间的起始偏移。两者合起来形成一次访问的地址：

```text
访问地址 = CTA 的 shared 基址 + 对象的分配偏移 + 对象内部的元素偏移
```

减少 shared 用量，需要把两件事接起来：分析哪些数据必须同时保留，再寻找紧凑的放置方案。前者关系到正确性，后者关系到资源开销。下面先建立这两个问题的模型，再看 Triton 如何根据程序取得信息、选择地址，最后把结果交给 lowering 和启动代码。

## 1. 空间分配的约束与目标

### 1.1 对象的大小、对齐和存活范围

为每个存储对象 i 记录三项信息：

| 信息 | 含义 | 来源 |
|---|---|---|
| 大小 `s_i` | 完整对象占多少字节 | 形状、元素类型、padding、多缓冲槽数，或目标指令的临时区要求 |
| 对齐 `a_i` | 起始偏移必须是几字节的整数倍 | 布局、操作属性及目标访问要求 |
| 活跃范围 `L_i` | 哪些程序位置需要保留这份存储 | 创建位置、直接使用、别名使用与控制流 |

分配器选择非负字节偏移 `o_i`。对象占据半开地址区间 `[o_i, o_i+s_i)`，必须满足：

```text
对齐：o_i % a_i = 0

共存：如果 L_i 与 L_j 重叠，
      则 o_i + s_i <= o_j，或者 o_j + s_j <= o_i

总量：H = max_i(o_i + s_i)
目标：在满足约束的方案中，让 H 尽量小
```

共存条件要求同时使用的两份数据有各自的位置。若两者的使用时间错开，就允许地址区间部分或全部重叠。复用地址省掉的是需要预留的空间，后一个对象仍要写入自己的数据。

把活跃范围画在横轴、字节地址画在纵轴，每个对象就是一个矩形：横向位置和长度由程序决定，高度由对象大小决定，分配器选择它的纵向位置。两个矩形在时间和地址上都重叠，就会让仍需保留的数据被覆盖。这是带固定时间范围的存储分配模型；加入对齐后，矩形的底边还只能落在特定地址上。[存储分配问题的矩形表示](https://drops.dagstuhl.de/entities/publication/10.4230/LIPIcs.ICALP.2020.86)

这里的时间范围描述编译器分析的程序位置。kernel 的资源需求和偏移在编译期确定，CTA 启动时按总量取得 shared 空间。

### 1.2 活跃数据总量给出下界

在任意位置 p，所有活跃对象都要有空间。因此：

```text
H_live = max_p Σ s_i    （求和对象：p ∈ L_i）
H >= H_live
```

`H_live` 是当前活跃范围模型给出的容量下界。若某个合法方案恰好达到它，就已经找到了这个模型下的最小总量。

通常还会遇到连续空间和对齐的限制。比如某一时刻有两个 1 KiB 空洞，一个 2 KiB 对象需要一整段连续地址，无法分别塞进两处。要求 8 KiB 对齐的对象，也只能从 0、8192、16384 等位置开始。空闲字节的合计与可用的连续地址，需要分别考虑。

这也解释了它与最简单的寄存器图着色模型的区别：后者把一个值放进一个等宽寄存器槽；shared 对象大小各异，一个对象可能跨越几千字节，还要满足起点对齐。冲突图可以帮助找出谁需要分开，具体地址仍需根据大小安排。

### 1.3 放置策略的设计空间

同一组对象可能有许多合法放法。常见选择包括：

| 策略 | 怎样选择位置 | 收益与代价 |
|---|---|---|
| 按出现顺序放入可用空洞 | 从低地址寻找满足大小、对齐和共存条件的位置 | 处理直接；早期决定可能妨碍后续大对象 |
| 按大小优先安排 | 先为大对象留连续空间，再放小对象 | 有利于避免大块被小对象分割；严格对齐的小对象可能被放得很高 |
| 比较多个候选方案 | 改变排序、空洞选择或作局部回退，比较总量 | 能改善部分碎片，编译时间也随之增加 |
| 联合调整执行顺序 | 改变数据的产生和消费位置，再重新分配 | 能降低共存需求，同时影响延迟隐藏、寄存器占用和同步 |

前三项在给定活跃范围下选择地址。最后一项改变了分配问题的输入，需要由调度变换同时保证数据依赖成立。空间分配 Pass 通常接收已经安排好的 IR，完成当前程序的地址规划。

Triton 3.8.0 采用大小优先的初始放置，再检查和修复冲突。后面既会看到它达到下界的情况，也会看到一个仍有改进余地的对齐案例。

## 2. 编译器怎样确定活跃范围

### 2.1 从存储对象追到最后一次使用

`ttg.local_alloc` 建立 shared 存储，结果是描述这份存储的 `memdesc`。创建视图会产生新的引用，视图的读取仍然使用原分配。因此，分配器需要把直接使用和别名使用合并，具体来源传播见[存储别名、访问区域与生命周期](../analysis/alias_liveness.md)。

`ttg.local_load` 把 shared 中的数据读成线程持有的 tensor。以后仅使用这个读出值时，shared 中的原数据可以结束生命周期；如果后面还会通过原引用或视图读取，就必须继续保留。

实际空间需求也有两种来源：

- **显式对象**：`local_alloc` 的大小由 allocation shape 和 shared encoding 决定。Padding 占据实际空间，多缓冲的槽位维度也计入大小。
- **隐式临时区（scratch）**：跨 warp 布局转换、归约等操作，在 lowering 时可能需要 shared。分配器通过目标相关的查询函数取得请求，普通操作的 scratch 在该操作执行期间存活。

因此，空间规划既要看 IR 中已有的分配，也要看后续 lowering 将要使用的中转空间。

### 2.2 从控制流中的活跃位置压成区间

对于直线代码，可以从创建位置跟到最后一次使用，得到 `[start,end)`。`end` 取最后一次使用编号加一，这样下一条操作可以从边界处开始复用。

分支和循环需要先分析控制流。一个值只要在某条可能执行的后续路径上还会使用，就必须继续保留；回边则会把下一轮的需求带回循环体。得到这类信息以后，Triton 的 [resolveLiveness](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Allocation.cpp#L396) 再将它压成分配器使用的一个区间：

```text
MLIR Liveness 得到 value 活跃的操作集合
    ↓ 对操作作后序编号
start = 活跃操作的最小编号
end   = 活跃操作的最大编号 + 1
    ↓ 合并该分配的所有别名区间
得到一个包住这些使用位置的 [start,end)
```

后序编号使 region 内的操作先编号，外面的 `scf.if`、`scf.for` 后编号。循环外的分配若在循环体里使用，范围就能够覆盖循环体，而不会在进入循环之前结束。

源码中取包围区间的部分是：

```cpp
auto liveOperations = liveness.resolveLiveness(value);
auto minId = std::numeric_limits<size_t>::max();
auto maxId = std::numeric_limits<size_t>::min();
llvm::for_each(liveOperations, [&](Operation *liveOp) {
  if (operationId[liveOp] < minId) {
    minId = operationId[liveOp];
  }
  if ((operationId[liveOp] + 1) > maxId) {
    maxId = operationId[liveOp] + 1;
  }
});
return Interval(minId, maxId);
```

这种表示方便排序和比较交集。代价是两个端点之间的空隙也被算入范围，某些路径之间“只会执行其中一条”的关系会被丢掉。于是它可能多保留空间。要进一步压缩，需要保留更精细的路径信息，或先调整 IR 中的分配位置。

### 2.3 分支：相同的访问行为，不同的分析精度

[control_flow.mlir](../../../../../examples/triton/shared_allocation/control_flow.mlir) 中，两条分支分别把 x、y 写入一个 512 字节的 buffer，再读取并返回。条件在整个 CTA 内一致，每次执行只进入一条分支。

下面是两种程序组织的结构，省略类型的部分用于显示操作位置；完整可运行 IR 在上述文件中：

```text
branch_local                      branch_hoisted
                                  a = local_alloc()  // 空分配
                                  b = local_alloc()  // 空分配
if cond:                          if cond:
    a = local_alloc(x)                local_store(x, a)
    u = local_load(a)                 u = local_load(a)
    yield u                          yield u
else:                             else:
    b = local_alloc(y)                local_store(y, b)
    v = local_load(b)                 v = local_load(b)
    yield v                          yield v
```

左边两份存储的创建和使用全部留在各自分支中，编号区间分离。右边把两个**没有初始写入**的分配提到分支前，真正写入仍在所选分支里；当前分析把两个分配的范围都延长到包含使用的 `if`，区间发生重叠。

原生分配结果为：

| 输入 | A 偏移 | B 偏移 | `ttg.shared` |
|---|---:|---:|---:|
| `branch_local` | 0 | 0 | 512 B |
| `branch_hoisted` | 0 | 512 | 1024 B |

从这两个程序实际执行的写入和读取看，一条路径仅使用一份数据。右边额外的 512 字节来自当前活跃区间表示保留的信息，而非多了一份同时使用的数据。若将写入也提前到分支之前，就改变了问题：两次写入都会执行，需要保证后写的数据不会破坏另一分支还可能读取的内容。

由此也能看清容量下界的口径：基于保守区间算出的 `H_live`，是**这个区间模型下**的下界。更精细的分析或不同的 IR 组织，可能得到更低的需求。

### 2.4 循环：下一轮读取延长了寿命

同一输入文件还比较了两种循环组织。A、B 均为 512 字节，每轮读出两者并累加到返回值：

```text
loop_external                     loop_local
A = local_alloc(x)
for i in range(n):                for i in range(n):
                                      A = local_alloc(x)
    u = local_load(A)                  u = local_load(A)
    B = local_alloc(y)                 B = local_alloc(y)
    v = local_load(B)                  v = local_load(B)
    acc += u + v                      acc += u + v
```

左边本轮读完 A 后，下一轮仍要读同一份 A。如果 B 覆盖 A 的地址，下一轮读到的就会是 y。A 的存储因此覆盖整个循环，原生结果为 A 偏移 0、B 偏移 512，总量 1024 字节。

右边每轮都会重新把 x 写入 A。本轮读取完成后，A 的空间可以交给 B；下一轮再写回 x。原生结果为两个偏移均为 0，总量 512 字节。这里 `n` 可以运行时才知道，循环体中的一次静态分配并不要求为每轮预留一份新地址。

两者的计算结果相同，但第二种增加了每轮写入 A 的工作。**更短的存储寿命可能降低容量，也可能增加搬运。** 是否值得改变程序，还要看实际瓶颈。跨线程覆盖所需的屏障会在第 6 节接到同步分析。

## 3. 一个达到容量下界的放置方案

### 3.1 三份数据的共存关系

[input.mlir](../../../../../examples/triton/shared_allocation/input.mlir) 使用三个输入 x、y、z，分别建立 A、B、C。A/C 各占 4096 字节，B 占 2048 字节；布局没有 padding，默认起点对齐为 16 字节。

```mlir
%a = ttg.local_alloc %x : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
%b = ttg.local_alloc %y : (tensor<16x32xf32, #reg>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
%u = ttg.local_load %a : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #reg>
%c = ttg.local_alloc %z : (tensor<32x32xf32, #reg>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
%v = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem, mutable> -> tensor<16x32xf32, #reg>
%w = ttg.local_load %c : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #reg>
```

三个读出的 tensor 最后都返回。按上述直线函数体从 0 编号，可以得到：

| 对象 | 大小 | 活跃区间 | 需要与谁共存 |
|---|---:|---|---|
| A | 4096 B | `[0,3)` | B |
| B | 2048 B | `[1,5)` | A、C |
| C | 4096 B | `[3,6)` | B |

A 的数据在位置 2 读入 `%u`，随后保留的是读出的 tensor。A/C 的 shared 寿命在位置 3 接续，可以复用。

此时 `H_live = max(4096+2048, 2048+4096) = 6144` 字节。将 A/C 放在 `[0,4096)`、B 放在 `[4096,6144)`，就达到下界。

![使用时间与 shared 地址的对应关系](../images/shared-lifetime-address.svg)

横轴上的位置由程序确定，纵轴上的位置由分配器选择。A/C 在横轴上相邻，因此可以使用相同高度；B 在两者存活期间都需要保留，因此单独占据上方的 2048 字节。

### 3.2 真实 IR 中的地址决定

运行 `allocate-shared-memory-nv` 后，[after.mlir](../../../../../examples/triton/results/shared_allocation/reuse/after.mlir) 中 A、B 的分配为：

```mlir
%0 = ttg.local_alloc %arg0 {allocation.offset = 0 : i32} : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
%1 = ttg.local_alloc %arg1 {allocation.offset = 4096 : i32} : (tensor<16x32xf32, #blocked>) -> !ttg.memdesc<16x32xf32, #shared, #smem, mutable>
```

A 的读取之后，C 使用相同的起点：

```mlir
%3 = ttg.local_alloc %arg2 {allocation.offset = 0 : i32} : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
```

模块属性为 `ttg.shared = 6144 : i32`，与上面的下界一致。三次分配的大小合计为 10240 字节，其中 A/C 轮流使用同一块空间，节省 4096 字节。

若把 C 的分配移到 A 的读取前面，三个对象就会同时存活，下界升到 10240 字节。原生结果为 A 在 0、C 在 4096、B 在 8192，总量也为 10240 字节。这个增加来自共存关系的变化；仅重新挑选偏移，无法消除这份容量需求。

## 4. Triton 如何构造地址方案

### 4.1 大小优先的初始放置

[Allocation.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Allocation.cpp#L167) 的入口把信息收集和地址选择串起来：

```cpp
void run() {
  getValuesAndSizes();
  resolveLiveness();
  computeOffsets();
}
```

前两步提供大小、对齐、别名和活跃区间。`computeOffsets` 先按大小降序稳定排序：

```cpp
llvm::stable_sort(
    buffers, [&](BufferT *A, BufferT *B) { return A->size > B->size; });

calculateStarts(buffers);
```

优先安排大对象，是为了让它们更容易取得连续空间，降低小对象先占位置后留下碎片的机会。这个依据写在源码注释中。大小相同时保留原顺序，使结果可重复。

`calculateStarts` 维护一组“候选偏移及其适用时间区间”。对象放进去以后，在它占用的那段时间抬高候选地址，同时保留前后时段可复用的起点。每个实际偏移都通过 `setOffsetAligned` 按对象对齐要求向上取整。

在 A/B/C 原顺序中，优先处理大小相同的 A、C，它们在不同时间使用起点 0；随后 B 需要同时避开两者，放到 4096。此处的过程由源码规则推演，工具输出直接记录的是最终偏移。

这些候选并不是已经验证过的空闲矩形。例如，放入活跃范围为 `[a,b)` 的对象后，实现可能仍在原偏移保留 `[range.start,b)` 这样的候选；它与刚放入的对象在时间上有交集。`calculateStarts` 用这些范围快速提供初始位置，随后由冲突图同时检查实际的活跃范围和地址范围，修复其中的重叠。两步分别负责提出方案和检查、修复方案。

### 4.2 共存关系与当前地址冲突

判断地址是否合法，需要同时比较活跃区间和地址区间：

```cpp
if (xOpRange.intersects(yOpRange) &&
    xSizeRange.intersects(ySizeRange)) {
  interference[x].insert(y);
}
```

`xOpRange` 来自第 2 节的分析；`xSizeRange` 则是当前候选的 `[offset, offset+size)`。这两个输入对应不同的问题：

| 关系 | 由什么决定 | 移动偏移后是否改变 |
|---|---|---|
| 两份数据需要共存 | 程序及活跃范围分析 | 保持不变 |
| 当前放法发生地址冲突 | 共存关系加当前地址 | 可以消失，也可以与别的对象产生新冲突 |

源码这里构造的是第二种图。A/B 虽然共存，放在两个不相交的地址区间后就没有冲突边。A/C 虽然地址相同，活跃区间分离，也没有冲突边。

### 4.3 修复冲突与结束条件

`allocate` 按对象顺序作 first-fit 着色：为当前对象选择没有被已着色邻居使用的最小颜色。颜色 0 的对象保留位置，其他对象越过当前冲突邻居的末尾，再按对齐取整。

移动一个对象，可能碰到原先没有冲突的另一个对象。因此实现会重新建图：

```cpp
GraphT interference;
buildInterferenceGraph(buffers, interference);
do {
  allocate(buffers, interference);
  buildInterferenceGraph(buffers, interference);
} while (!interference.empty());
```

为什么这个过程能够逐步停下来？对普通地址重叠约束，可以沿固定的对象顺序理解。每轮重新着色时，尚未处理的对象颜色为 `-1`，不会影响当前颜色选择。若排在前面的一组对象已经互不冲突，它们依次处理时都能选到颜色 0，保持原位置；后面新出现的冲突也不会把这个前缀推走。

接着处理下一个对象：若它与固定前缀冲突，就向更高地址越过冲突对象，并按对齐取整。它不会退回已越过的位置。前缀中的对象有限，越过这些对象后，当前对象也能保持颜色 0，成为固定前缀的一部分；后续对象继续按相同方式处理。

这条规则通过增加地址空间消除冲突。它没有为了压缩总量而回头重排整个方案，所以停止条件是**没有地址冲突**。最终容量取所有对象末尾的最大值：

```cpp
allocation->sharedMemorySize =
    std::max(allocation->sharedMemorySize, x->offset + x->size);
```

## 5. 对齐案例：合法方案仍可能浪费空间

保持 A/B/C 的原顺序，只给 B 增加 `alignment = 8192 : i32`。大小优先策略仍让 A/C 位于 0，B 的候选起点原本是 4096，向上取整后变成 8192。

[实际输出](../../../../../examples/triton/results/shared_allocation/aligned/after.mlir)的总量升到 10240 字节。这个例子与“C 提前”得到相同总量，但它的共存集合和 `H_live = 6144` 都没有变化。

### 5.1 交换放置次序可以消除空洞

先为 B 选择起点 0，再让 A/C 共用起点 2048，可以得到另一份方案：

| 对象 | 当前 Pass 的偏移 | 另一份合法方案的偏移 | 对齐检查 |
|---|---:|---:|---|
| A | 0 | 2048 | 2048 是 16 的整数倍 |
| B | 8192 | 0 | 0 满足 8192 字节对齐 |
| C | 0 | 2048 | 2048 是 16 的整数倍 |
| 总量 | 10240 B | 6144 B | 两份方案都满足约束 |

右列是按约束构造的比较方案。检查它只需要三步：B 与 A/C 的地址分别为 `[0,2048)` 和 `[2048,6144)`，没有重叠；A/C 只在不同时段使用相同地址；所有起点符合对齐。它达到活跃下界，因此在当前模型中最优。

![相同对齐要求下，两种放置次序产生不同的总量](../images/shared-allocation-alignment.svg)

图中左边 4096 到 8192 的空洞来自“先把 A/C 放低，再对齐 B”的选择。B 也可以从 0 开始，严格对齐本身并没有强迫这 4096 字节空洞出现。

### 5.2 从结果判断优化应该改哪里

这几组结果区分了三个方向：

- **共存需求变大**：C 提前使三份数据同时存在。要降低空间，需要改变生产或消费位置、缩小对象等。
- **分析保留得过多**：空分配外提后，分支使用被包进重叠区间。可以考虑更精细的活跃关系，或把分配留在使用它的区域。
- **放置策略留下空洞**：B 的对齐案例有更紧凑的合法方案。可以尝试对齐优先、多个排序候选或局部重排。

这些改进各有成本。更细的分析增加编译工作和状态复杂度；调整执行位置可能改变搬运与延迟重叠；尝试更多地址方案需要更多搜索。观察到 shared 总量大以后，先找出是哪类原因，才能选择有效的优化位置。

## 6. 临时区、执行地址与同步

### 6.1 隐式 scratch 也参与同一份规划

[scratch.mlir](../../../../../examples/triton/shared_allocation/scratch.mlir) 先建立 512 字节的显式 buffer，再执行需要跨 warp 通信的 128 元素 FP32 布局转换，最后读取原 buffer。真实分配输出为：

```mlir
%0 = ttg.local_alloc %arg0 {allocation.offset = 0 : i32} : (tensor<128xf32, #blocked>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
%1 = ttg.convert_layout %arg0 {allocation.offset = 512 : i32} : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
%2 = ttg.local_load %0 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked>
```

转换需要的 512 字节 scratch 与原 buffer 共存，所以总量为 1024 字节。将原 buffer 的读取移到转换前面，两者就能复用偏移 0，总量降为 512 字节。

这个判断与 A/C 复用相同，区别是 scratch 请求来自 lowering 的实现需求。改变布局或目标通信指令，也可能改变请求大小；具体计算见[布局转换的通信与成本](../layouts/conversions.md)。

### 6.2 偏移进入指针，总量进入启动参数

[attachAllocationSizeAndOffsetAttr](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.cpp#L6) 将对象偏移附到操作上，并写入模块总量。

随后 [getSharedMemoryBase](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/Utility.cpp#L1569) 读取偏移，形成 shared 基址加字节偏移的指针。以原顺序的 B 为例，先得到 `shared_base + 4096`，再由 shared encoding 计算某个元素在 B 内部的偏移。

NVIDIA 后端的 [compiler.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L469) 把 `ttg.shared` 写入 `metadata["shared"]`，启动端 [driver.c](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L968) 再传给 CUDA launch 的动态 shared 配置。每个 CTA 都取得自己的一份空间。

因此，复用主要改变每 CTA 的容量需求。假设可用 shared 为 96 KiB，其他资源充足，40 KiB/CTA 可容纳两份，52 KiB/CTA 只能容纳一份。真实驻留数量还取决于线程、寄存器和资源分配粒度。容量下降是否改善耗时，需要进一步看驻留是否受 shared 限制，以及程序是否因此增加了搬运或等待。

### 6.3 地址复用带来的读后写依赖

A 的读取与 C 的写入在 IR 中有先后关系，CTA 中各个线程却可能进度不同。较快线程开始写 C 时，较慢线程可能仍在读取 A。

对 A/B/C 原程序运行同步分析，[with_barriers.mlir](../../../../../examples/triton/results/shared_allocation/reuse/with_barriers.mlir) 在复用处加入：

```mlir
%2 = ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
ttg.barrier local
%3 = ttg.local_alloc %arg2 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
```

屏障保证参与线程完成旧读取后，才开始覆盖新数据。前面两种循环组织还给出了一组容量与同步的对照：

| 程序 | Shared 总量 | 同步分析后循环体中的 `ttg.barrier local` |
|---|---:|---:|
| `loop_external`：循环外保留 A | 1024 B | 2 条 |
| `loop_local`：每轮重建 A，并与 B 复用地址 | 512 B | 4 条 |

在 [loop_local 的实际 IR](../../../../../examples/triton/results/shared_allocation/loop_local/with_barriers.mlir) 中，四条屏障依次保护：上一轮读 B → 本轮写 A、写 A → 读 A、读 A → 写 B、写 B → 读 B。循环外版本也需要保护 B 的跨轮读写，具体位置见 [loop_external](../../../../../examples/triton/results/shared_allocation/loop_external/with_barriers.mlir)。因此，逐条对照读写关系，才能看清每轮重写和地址复用怎样改变同步安排。

这里统计的是该阶段 IR 中的静态屏障条数。循环内版本减少了预留空间，同时增加了每轮写 A 和同步的工作；运行收益需要结合实际执行时间判断。

**安全复用同时依赖空间安排和执行顺序。** 分配器选出可共享的地址，同步分析根据这些地址及读写关系保护复用；含异步操作时，还需要相应的完成协议。具体分析留在下一篇[依赖、屏障与异步完成](../analysis/synchronization.md)。

## 7. 观察与练习

[观察脚本](../../../../../examples/triton/shared_allocation/observe.py)生成九组原生结果，包括 A/B/C、对齐、scratch、分支和循环。正文中的表格可与[参考报告](../../../../../examples/triton/results/shared_allocation/report.json)直接对照。

在 blog 仓库根目录运行以下命令，会把本次结果写到本地 `runs/`：

```bash
python3 examples/triton/shared_allocation/observe.py \
  --out examples/triton/runs/shared_allocation
```

若单独查看分配前后变化，可直接调用工具，`<triton-opt>` 替换成已构建工具的路径：

```bash
<triton-opt> examples/triton/shared_allocation/input.mlir \
  --allocate-shared-memory-nv='compute-capability=89 ptx-version=88'
```

完整路径、控制流输入的分段运行方式和复制练习输入的方法见 [README](../../../../../examples/triton/shared_allocation/README.md)。

1. **推演。** B 保持 8192 字节对齐，C 提前到 A 的读取之前。还能达到 6144 字节吗？给出容量下界，再构造一份满足对齐的放置方案。
2. **局部修改。** 复制实验输入，将 `control_flow.mlir` 中 `loop_external` 的 A 初始化改为每轮执行一次 `ttg.local_store %x, %a`，保留循环外的空分配。先判断每轮数据是否还需要跨回边保留，再预测当前区间分析是否会允许 A/B 共用地址。运行分配 Pass，检查偏移和总量，并解释两种判断之间的关系。

## 8. 实现范围与资料

源码对应 Triton 3.8.0，commit `c01b6774b1865984607d89d89d3a10833de92037`。九组结果由原生 Pass 在 NVIDIA sm_89 目标下产生；它们验证分配和同步分析的 IR 结果，未执行 GPU 数值或性能测量。第 5 节的紧凑方案由大小、对齐和共存约束验证，未替换 Triton 的分配实现。

空间模型首先按普通单 CTA 对象解释。实际分配器还为可能并行执行的异步 region 增加共存约束，并为 partitioned shared 对象加入物理分区约束；这些需求随现代后端与 warp 分工继续展开。普通 scratch 的单操作生命周期也依赖对应 lowering 完成内部使用，函数级 scratch 等特殊对象采用更长范围。

- [Allocation.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Allocation.cpp)：`resolveLiveness`、`computeOffsets`、`calculateStarts`、`buildInterferenceGraph`、`allocate`。
- [Allocation.h](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Analysis/Allocation.h#L191)：对齐后的偏移写入。
- [MLIR Liveness](https://mlir.llvm.org/doxygen/classmlir_1_1Liveness.html)：控制流中的活跃位置查询；Triton 的区间构造以上述固定版本实现为准。
- [Algorithms for Compile-Time Memory Optimization](https://dl.acm.org/doi/10.5555/314500.315082)：`computeOffsets` 注释指向的算法资料。
