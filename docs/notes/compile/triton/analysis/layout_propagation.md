---
order: 30
title: 布局传播、转换消除与重算
---

# 布局传播、转换消除与重算

[布局转换的通信与成本](../layouts/conversions.md)把 `ttg.convert_layout` 落实成了局部值重排、shuffle 或 shared 读写。它让两种布局下的计算能够交接，也为交接付出了指令、存储和同步成本。接下来的问题是：**哪些计算可以直接采用相邻操作的布局，让一部分交接从程序中消失？**

逐元素加法给出了一个基本条件：只要同一逻辑位置的两个输入交给同一个线程，计算就能进行。线程拿到 `x[i]` 后可以直接算 `x[i]+1`。如果先把 `x` 换一种分布，再加一，最后换回来，就可能多做了两次通信。

Triton 的 `RemoveLayoutConversions` Pass 会协调这些布局。它先从需要保留布局的操作出发，将候选布局向使用者传播；再根据选定布局改写计算。对于剩下的转换，它会尝试在目标布局重新生成结果，或者将转换移到较小、较窄的值上。三种处理分别改变计算的布局、计算的生成位置和转换的位置。

## 1. Pass 的处理顺序

### 1.1 把布局看成带约束的数据流图选择

给每个张量值 v 选择布局 `L_v`。每项操作规定输入与输出布局之间允许怎样对应：逐元素操作可以共享同一分工，归约要投影掉一个轴，矩阵指令要求特定片段。若生产者与消费者的选择不兼容，就需要在数据流边上转换。

一个用于思考的总成本模型是：

```text
总成本 = 各操作的计算与访存成本之和
       + 各数据流边的布局转换成本之和
       + 活跃值占用片上资源的成本
```

第一项包括访存和计算，第二项包括局部重排、shuffle 或 shared 通信，最后一项提醒我们保留更多值会占用片上资源。选择必须同时满足每项操作的布局约束，并让转换前后对应同一个逻辑元素。这个模型解释了全局协调的困难：让一个 load 更便宜的布局，可能使两个消费者都多做通信；复制一段便宜计算，又可能消除其中一条转换。

可以枚举候选并联合优化，也可以在小区域内搜索，或像当前 Pass 一样先固定高成本边界，再传播与局部修正。Triton 3.8.0 使用后者：锚点缩小自由度，候选传播发现兼容分工，冲突裁决选定一个方向，重算与前移再修补剩余边界。它没有直接求解上面这个总成本表达式。后面的三个实验分别展示这几类选择怎样改变真实通信。

### 1.2 保留约束，调整可以改变的计算

load 的布局影响哪些线程读取哪些地址，矩阵指令的操作数也有片段分布要求。这些操作为周围计算提供布局来源。源码把这样的起点称为 **anchor，锚点**。加法、乘法、索引构造等操作则有较大的调整空间。

这一过程需要同时维护两层关系：逻辑元素仍进行原来的运算，执行这些运算的线程及局部槽位可以改变。传播阶段记录候选，改写阶段才修改 IR；有多个来源时，必须先决定采用哪个候选，再接好其他来源。

| 处理 | 从哪里取得信息 | 怎样改变程序 |
|---|---|---|
| 前向传播与改写 | 锚点的布局、SSA 使用关系、操作的布局推导规则 | 让后续计算沿用选定布局，在冲突边界补转换 |
| 反向重算 | 剩余转换要求的目标布局、生产者依赖及成本 | 在目标布局重建一段计算，用新结果替换转换 |
| 转换前移 | 扩展位宽、广播、条件分支等结构 | 让转换处理更少数据，或只在需要的路径上执行 |

### 1.3 分析结果怎样交给下一步

[`runOnOperation`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L1592) 按以下顺序组织这些工作：

```text
initAnchorLayout → propagateLayout → resolveConflicts → rewrite
                                  ↓
                       清理已成为恒等的转换
                                  ↓
          backwardRematerialization → 清理转换，重复到没有变化
                                  ↓
                hoistConvert：调整剩余转换的位置
                                  ↓
                 清理死计算、循环参数和控制流
```

前向传播可以让一条转换两端采用相同布局；清理随后删除这条转换。反向重算可能为其他转换提供已经生成好的目标布局值，因此它会重复执行。最终留下的转换，再由上一章的 lowering 生成通信。

下面使用固定的原生 Pass 观察完整前后 IR。各阶段的内部判断根据同一版本源码逐步推导。

## 2. 前向传播：让加法沿用 load 的布局

### 2.1 两次转换之间的一次加法

主例计算一个 `32×2` 张量的 `Y = X + 1`，输入输出都是连续行主序数组，使用一个 warp。沿用上一章的两种布局：

| 编码 | 每线程局部值 | lane 分工 |
|---|---|---|
| `#src` | 同一行的两列 | lane `l` 持有第 `l` 行 |
| `#dst` | 两行的同一列 | 相邻 lane 分别持有这一组两行的第 0、1 列 |

从 `#src` 转到 `#dst` 需要相邻 lane 交换部分元素。输入 IR 在加法前后各安排一次转换。下面是完整输入中的计算与写回部分；此前的 `%src_ptr` 按 `2*i+j` 读取 X，`%src_offset` 是同一逻辑偏移：

```mlir
%v = tt.load %src_ptr : tensor<32x2x!tt.ptr<f32>, #src>
%converted = ttg.convert_layout %v : tensor<32x2xf32, #src> -> tensor<32x2xf32, #dst>
%one = arith.constant dense<1.0> : tensor<32x2xf32, #dst>
%sum = arith.addf %converted, %one : tensor<32x2xf32, #dst>
%back = ttg.convert_layout %sum : tensor<32x2xf32, #dst> -> tensor<32x2xf32, #src>
%ybase = tt.splat %y : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #src>
%yptr = tt.addptr %ybase, %src_offset : tensor<32x2x!tt.ptr<f32>, #src>, tensor<32x2xi32, #src>
tt.store %yptr, %back : tensor<32x2x!tt.ptr<f32>, #src>
```

完整地址构造在 [forward.mlir](../../../../../examples/triton/layout_propagation/forward.mlir)。其中 `#src`、`#dst` 的实际定义为：

```mlir
#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
```

`arith.addf` 只需要把一加到每个元素上。它可以在 `#src` 下执行，这样 load 的值直接交给加法，加法的结果直接交给 store。

![前向传播将加法与常量改为源布局，消除往返转换](./images/layout_propagation_forward.svg)

### 2.2 从哪个值开始传播

[`isLayoutAnchor`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L200) 对 load/store 的判断是：

```cpp
if (isa<LoadOp, StoreOp>(op))
  return isExpensiveLoadOrStore(op);
```

这里的 `isExpensiveLoadOrStore` 是一个具体的规模启发式：单值访问视为便宜；张量元素数小于 CTA 线程数时也视为便宜；其余访问视为需要保留布局。本例是 64 个元素、32 个线程，因此 load 属于锚点。

`initAnchorLayout` 将 load 结果 `%v` 的原编码 `#src` 放进候选集合。张量函数参数也作为起点；dot、原子操作和部分描述符操作有各自的锚点规则。store 没有结果值，它的输入布局需求通过后面的操作数重写得到维护。

常量没有从 load 派生，但可以直接在需要的布局下生成；它无需先成为传播起点。

### 2.3 候选怎样沿 SSA 前进

[`setEncoding`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L245) 的核心判断是：

```cpp
Attribute dstEncoding;
if (isa<ConvertLayoutOp>(op)) {
  // Try to remove the convert by making the dst encoding match the source
  // encoding.
  dstEncoding = encoding;
} else {
  dstEncoding = inferDstEncoding(op, encoding);
}
if (dstEncoding)
  hasChanged |= layouts[value].encodings.insert(dstEncoding);
```

遇到 `convert_layout`，它尝试让结果沿用输入候选。对于其他操作，它调用 `inferDstEncoding`，根据输入候选推导结果候选。逐元素操作通常返回同一编码；改变形状或轴含义的操作使用专门的推导规则。

主例沿 load 的数据流得到以下候选。这个表是对源码过程的推演，此时尚未修改原 IR：

| 值 | 原编码 | 新得到的候选 | 原因 |
|---|---|---|---|
| `%v` | `#src` | `{#src}` | load 锚点 |
| `%converted` | `#dst` | `{#src}` | 转换结果尝试沿用输入 |
| `%sum` | `#dst` | `{#src}` | 逐元素加法保持对应关系 |
| `%back` | `#src` | `{#src}` | 继续沿用加法结果布局 |

`propagateLayout` 使用工作队列。某个值的候选集合增加后，将它加入队列，继续检查它的使用者；集合没有变化时，这条路径停止。遇到多条数据流，候选可以逐步汇集到同一个值。当前主例的这些值只有一个候选，因此冲突处理直接保留 `#src`。

### 2.4 按选择改写操作和常量

选定 `%sum` 使用 `#src` 后，加法的两个张量输入也要使用匹配的布局。`rewriteGenericOpInPlace` 遍历输入，调用 `getValueAs` 取得所需编码的值，并修改结果类型。

[`getValueAs`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L453) 对编码已经相同的输入直接返回；不同时先建立一条转换：

```cpp
if (cast<RankedTensorType>(value.getType()).getEncoding() == encoding)
  return value;
OpBuilder rewriter(value.getContext());
rewriter.setInsertionPointAfterValue(value);
auto tmpType = tensorType.cloneWithEncoding(encoding);
Value converted =
    ConvertLayoutOp::create(rewriter, value.getLoc(), tmpType, value);
// TODO: we could cache the conversion.
return converted;
```

于是 `%converted` 的两端都可以变为 `#src`，这条转换成为恒等。加法用到的常量最初在 `#dst` 下；改写可以先给它补转换，随后常量相关的 canonicalization 直接生成 `#src` 常量。第二次转换 `%back` 也变为恒等并被删除。

实际 Pass 之后，计算部分变为：

```mlir
%cst = arith.constant dense<1.000000e+00> : tensor<32x2xf32, #blocked>
%10 = tt.load %9 : tensor<32x2x!tt.ptr<f32>, #blocked>
%11 = arith.addf %10, %cst : tensor<32x2xf32, #blocked>
%12 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #blocked>
%13 = tt.addptr %12, %7 : tensor<32x2x!tt.ptr<f32>, #blocked>, tensor<32x2xi32, #blocked>
tt.store %13, %11 : tensor<32x2x!tt.ptr<f32>, #blocked>
```

printer 将原 `#src` 编码打印为 `#blocked`。`%10`、`%11` 和 `%13` 分别是加载结果、加法结果和输出地址，沿同一布局完成 `Y[i,j] = X[i,j]+1`。

### 2.5 从 IR 的消除追到通信指令

将[优化前](../../../../../examples/triton/results/layout_propagation/forward/before.mlir)和[优化后](../../../../../examples/triton/results/layout_propagation/forward/after.mlir)分别直接交给 LLVM/NVIDIA 后端，搬运相关的实际 PTX 如下。先看[优化前](../../../../../examples/triton/results/layout_propagation/forward/before.ptx.txt)：

```ptx
ld.global.v2.b32 { %r1, %r2 }, [ %rd1 + 0 ];
shfl.sync.bfly.b32 	%r10, %r9, 1, 31, -1;
shfl.sync.bfly.b32 	%r16, %r15, 1, 31, -1;
st.global.v2.b32 [ %rd2 + 0 ], { %r3, %r4 };
```

再看[优化后](../../../../../examples/triton/results/layout_propagation/forward/after.ptx.txt)：

```ptx
ld.global.v2.b32 { %r1, %r2 }, [ %rd1 + 0 ];
st.global.v2.b32 [ %rd2 + 0 ], { %r3, %r4 };
```

加法仍然执行，global 输入输出也保留。消失的是两次 shuffle 及其相关值选择。这把布局层的决定接到了上一章的通信实现：统一相邻计算的布局，能够直接减少生成程序中的交换指令。

### 2.6 消费者要求另一种布局时

若 store 的指针仍采用 `#dst`，load 和 store 两端的布局需求就不同。加法可以移到 `#src` 下，但写回前仍需要一次转换。`boundary.mlir` 使用这种输入，实际结果的关键部分为，其中 `#blocked`、`#blocked1` 分别对应 `#src`、`#dst`：

```mlir
%10 = tt.load %9 : tensor<32x2x!tt.ptr<f32>, #blocked>
%11 = arith.addf %10, %cst : tensor<32x2xf32, #blocked>
%12 = ttg.convert_layout %11 : tensor<32x2xf32, #blocked> -> tensor<32x2xf32, #blocked1>
tt.store %22, %12 : tensor<32x2x!tt.ptr<f32>, #blocked1>
```

完整[前后差异](../../../../../examples/triton/results/layout_propagation/boundary/changes.diff.txt)显示，转换从加法前移到了加法后，数量保持为一。直接重算整个生产链会遇到需要保留的 load；反向重算在这处停止。编译器保留两端的访存布局，通过转换连接它们。

## 3. 多个来源：候选冲突怎样取舍

一个加法的两个输入可能来自不同布局。为单独观察这种冲突，使用两个已带编码的张量参数；这些函数作为原生 IR 测试入口，直接保留输入输出的类型契约。

下面各例使用一维 128 元素、两个 warp 的编码：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
```

将 `#blocked` 简称为 A、`#blocked1` 简称为 B。这里 `r` 是线程内槽位，`l` 是 lane 编号，`w` 是 warp 编号。两种布局的执行位置到逻辑下标关系为：

```text
A(r,l,w) = 64*r + 32*w + l
B(r,l,w) = 64*w + 2*l + r
```

它们都让每线程持有两个值，但线程和槽位的分工不同。冲突例子的输入函数为：

```mlir
tt.func public @conflict(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked1>) -> tensor<128xf32, #blocked> {
  %0 = ttg.convert_layout %arg1 : tensor<128xf32, #blocked1> -> tensor<128xf32, #blocked>
  %1 = arith.addf %arg0, %0 : tensor<128xf32, #blocked>
  tt.return %1 : tensor<128xf32, #blocked>
}
```

`%arg0` 提供 A 候选，`%arg1` 提供 B 候选。B 沿 `%0` 传播到加法，A 也从另一个输入到达加法。因此加法结果收集到两个候选。

[`resolveConflicts`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L358) 用以下规则选择：

```cpp
Attribute encoding = *info.encodings.begin();
bool isLoadOrStore =
    op && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(op);
for (Attribute e : info.encodings) {
  if ((isLoadOrStore && isa<BlockedEncodingAttr>(e)) ||
      (!isLoadOrStore && isa<MmaEncodingTrait>(e))) {
    encoding = e;
    break;
  }
}
info.encodings.clear();
info.encodings.insert(encoding);
```

load/store/原子操作的结果有 Blocked 候选时优先选它；其他操作有 MMA 候选时优先选 MMA；其余情况保留集合中最先进入的候选。本例是加法，两个候选都是 Blocked，所以由候选顺序决定。

初始化按参数顺序放入工作队列，而处理时取队尾。这个输入的第二个参数 B 先被处理，B 先到达加法。最终函数变为：

```mlir
tt.func public @conflict(%arg0: tensor<128xf32, #blocked>, %arg1: tensor<128xf32, #blocked1>) -> tensor<128xf32, #blocked> {
  %0 = ttg.convert_layout %arg0 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
  %1 = arith.addf %0, %arg1 : tensor<128xf32, #blocked1>
  %2 = ttg.convert_layout %1 : tensor<128xf32, #blocked1> -> tensor<128xf32, #blocked>
  tt.return %2 : tensor<128xf32, #blocked>
}
```

加法改在 B 下执行，A 输入先转成 B，结果为了满足函数声明再转回 A。实际转换数从一条变成两条。这展示了当前冲突启发式的一项局限：它按局部偏好和候选顺序选择，尚未把函数出口所需的转换总成本纳入全局比较。

同一 Pass 可以改善前面的往返转换，也可以在这个冲突例子中作出更差的局部选择。观察一次优化时，需要继续核对转换的位置、两端约束和生成代价。

## 4. 反向重算：在目标布局生成结果

### 4.1 搬运一个索引，还是重新算出它

前向传播从已有布局向后走。反向重算从一条仍存在的转换出发，问：它要求的目标布局，能否由前面的计算直接产生？

对 `range + base` 这样的索引计算，线程可以根据自己在目标布局下负责的逻辑下标，直接算出同一个结果。这样省去了索引值的交换。如果原结果还有另一种布局的消费者，就保留原计算并增加一份；如果只有被替换的转换使用它，旧计算可以被删除。

下面的函数同时返回 A、B 两种布局的 `base+i`，明确保留了旧版本的使用者：

```mlir
tt.func public @remat_range(%arg0: i32) -> (tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
  %1 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked>
  %2 = arith.addi %0, %1 : tensor<128xi32, #blocked>
  %3 = ttg.convert_layout %2 : tensor<128xi32, #blocked> -> tensor<128xi32, #blocked1>
  tt.return %2, %3 : tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>
}
```

A、B 沿用第 3 节定义。比如逻辑下标 65 在 A 中由 warp 0、lane 1、槽位 1 持有，在 B 中由 warp 1、lane 0、槽位 1 持有。原方案要把 `base+65` 交给另一个 warp；新方案让目标线程自己计算 `base+65`。

### 4.2 沿生产者收集反向切片

[`backwardRematerialization`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L1183) 先调用 `getRematerializableSlice`，以转换输入为根、以 B 为所需布局，逐步收集必须重建的值和对应编码：

```text
转换要求输入 %2 使用 B
  └─ addi 的两个输入都需要 B
       ├─ make_range：可以直接用 B 表示 0..127
       └─ splat(base)：可以直接生成 B 下的各局部值
                      └─ base 是标量，沿用原值
```

“切片”就是为产生这个目标结果而需要处理的生产者集合。对每个张量输入，`inferSrcEncoding` 根据输出需求反推输入需求；标量无需布局转换。已经具有目标编码的值可以直接复用。

收集过程还会检查已有的目标布局版本。如果已有版本支配当前使用处，就复用它，并停止追踪它的生产者。对应的缓存按 `(原值, 目标编码)` 索引，支配检查保证新引用在使用之前已经定义。

可重建性还需要操作允许。

[`canBeRemat`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L653) 对访存、原子和 dot 的处理为：

```cpp
if (isa<LoadOp, StoreOp>(op))
  return !isExpensiveLoadOrStore(op);
if (isa<AtomicRMWOp, AtomicCASOp, DotOpInterface>(op))
  return false;
```

本例的 range、splat、整数加法都通过检查。规模较大的 load 则会使这次完整切片重算失败；因此第 2 节的 load 边界通常留下一次实际转换。形状推导失败、同一个值被要求两种冲突编码等情况，也会阻止这条重建路径。

### 4.3 按依赖顺序重建，替换转换

切片通过成本检查后，`rewriteSlice` 按依赖顺序建立新操作，维护旧值到新值的映射。一般操作的关键代码是：

```cpp
Operation *newOp = builder.clone(*op, mapping);
for (auto [old, newV] : llvm::zip(op->getResults(), newOp->getResults())) {
  auto it = layout.find(old);
  if (it == layout.end())
    continue;
  auto newType =
      cast<RankedTensorType>(old.getType()).cloneWithEncoding(it->second);
  newV.setType(newType);
  addRematValue(old, it->second, newV);
}
```

`mapping` 将新加法的输入连接到新 range 和新 splat；新结果类型使用切片计算出的目标编码。最后用这个新结果替换原 `convert_layout` 的结果，并删除转换。

实际输出为：

```mlir
tt.func public @remat_range(%arg0: i32) -> (tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
  %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
  %2 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked1>
  %3 = tt.splat %arg0 : i32 -> tensor<128xi32, #blocked>
  %4 = arith.addi %0, %2 : tensor<128xi32, #blocked1>
  %5 = arith.addi %1, %3 : tensor<128xi32, #blocked>
  tt.return %5, %4 : tensor<128xi32, #blocked>, tensor<128xi32, #blocked1>
}
```

原来的三个计算各有了 A、B 两个版本。返回值 `%5` 和 `%4` 对应相同的逻辑数组，执行分布各自满足函数声明。

原生 shared 分配结果也发生了变化：优化前为这条跨 warp 转换准备 512 字节临时区，优化后为 0。代价则是多生成了一组局部索引计算。这个选择把“搬运已算出的值”换成了“在使用它的位置计算”。

## 5. 重算成本：为什么三次 sin 接受，四次拒绝

### 5.1 区分移动计算与重复计算

重算会不会增加工作，取决于旧计算是否仍然存活。`isRematBeneficial` 先找出切片中被外部操作使用的值，再沿操作数向前标记它们的依赖。那些仍被外部使用的计算，即使生成了目标布局版本也必须保留，新增版本会产生额外开销。

对于 `remat_range`，`tt.return` 直接使用原来的 A 结果，所以整条旧索引计算链仍然存活。若只返回 B 结果，旧链在替换转换之后就没有使用者，清理可以将其删除。

### 5.2 当前源码使用的成本模型

[`getConvertCost`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L1014) 先将纯线程内重排的转换成本记为 0；对于需要跨线程通信的转换，按以下方式估计：

```cpp
auto convertLayoutBytes = getByteCount(convertSrc, 32, 32);
// We measure costs in standardised milli-SM-cycles. The smem load
// and store each cost 8 * convertLayoutBytes, and then we double
// it to account for extra cost due to synchronisation.
return 32 * convertLayoutBytes;
```

`getByteCount` 对元素数至少取 32、位宽至少取 32。这是按 shared 往返估计通信成本的保守口径，系数还包含同步开销。源码将单位称为标准化 milli-SM-cycles；这些数是比较方案的启发式分值，实际运行时间需要测量。

128 个 `f32` 元素的转换分值为：

```text
估计字节数 = max(128,32) × max(32,32) / 8 = 512
转换成本   = 32 × 512 = 16384
```

算术重算则区分便宜操作和较贵的数学操作：

```cpp
int64_t multiplier = isExpensiveMathOp(op) ? 8 : 1;
for (Value result : op->getResults()) {
  Attribute rematEncoding = layout.lookup(result);
  int64_t cost = multiplier * getByteCount(result);
  // If the new layout increases the amount of work that needs to happen
  // on each thread, account for that.
  unsigned factor = getCostFactor(result, rematEncoding);
  if (!isOpUsedOutsideSlice)
    factor -= 1;
  rematerialisationCost += cost * factor;
}
```

`getCostFactor` 比较新旧布局下每线程的独立元素数，至少取 1。若旧操作只在切片内使用，替换后可以消失，就从 factor 中减去 1，估计新增工作。两种布局每线程工作量相同时，纯粹把计算移过去的算术增量为 0；保留旧计算并新增一份时，增量为一份。

当前规则将常量记为零成本，将 `sin` 等列出的数学操作按 8 倍字节数计费，普通算术按 1 倍计费。range/splat 在下面的示例中没有额外计费项。最终接受条件是：

```cpp
return convertLayoutCost >= rematerialisationCost;
```

### 5.3 受控改变计算链长度

仍然使用 A、B 两种布局，同时返回旧 A 结果和转换后的 B 结果。将索引转成浮点数，加上运行时标量 `base`，再连续执行三次或四次 `sin`。三次版本的完整函数为：

```mlir
tt.func public @cost_sin3(%arg0: f32) -> (tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>) {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
  %1 = arith.sitofp %0 : tensor<128xi32, #blocked> to tensor<128xf32, #blocked>
  %2 = tt.splat %arg0 : f32 -> tensor<128xf32, #blocked>
  %3 = arith.addf %1, %2 : tensor<128xf32, #blocked>
  %4 = math.sin %3 : tensor<128xf32, #blocked>
  %5 = math.sin %4 : tensor<128xf32, #blocked>
  %6 = math.sin %5 : tensor<128xf32, #blocked>
  %7 = ttg.convert_layout %6 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
  tt.return %6, %7 : tensor<128xf32, #blocked>, tensor<128xf32, #blocked1>
}
```

这里只有链长度发生变化；两种布局都让每个线程处理两个独立元素，因此 factor 为 1。旧结果仍被返回，新增计算全部计入成本：

| 新增计算 | 三次 sin | 四次 sin |
|---|---:|---:|
| `sitofp` | 512 | 512 |
| `addf` | 512 | 512 |
| 数学操作 | `3×8×512 = 12288` | `4×8×512 = 16384` |
| 重算总成本 | **13312** | **17408** |
| 与转换成本 16384 比较 | 接受重算 | 保留转换 |

实际原生 Pass 与这项推导一致：

| 结果 | 三次 sin | 四次 sin |
|---|---:|---:|
| 优化前 `math.sin` 数量 | 3 | 4 |
| 优化后 `math.sin` 数量 | 6 | 4 |
| 剩余 `convert_layout` | 0 | 1 |
| 分配的 shared 临时区 | 0 B | 512 B |

[三次版本输出](../../../../../examples/triton/results/layout_propagation/cost_sin3/after.mlir)保留两条独立的 sin 链；[四次版本输出](../../../../../examples/triton/results/layout_propagation/cost_sin4/after.mlir)只计算一次，再通过转换交接。计算结果的定义相同，变化的是怎样为两种执行分布提供这些结果。

这个比较也说明了两个检查的分工：`sin` 可以在另一种布局下计算，属于可行的重建；是否值得额外执行整条链，由成本模型决定。该模型包含有限的操作权重和每线程工作量估计，资源占用与真实目标指令的全部差异仍需后续产物和测量补充。

## 6. 转换前移：先交换窄值，再扩展位宽

有时生产者的布局必须保留，整段重算无法通过，但转换仍能换一个位置。例如输入是 A 布局的 `f16`，先扩展到 `f32`，再转换为 B：

```mlir
tt.func public @extension(%arg0: tensor<128xf16, #blocked>) -> tensor<128xf32, #blocked1> {
  %0 = arith.extf %arg0 : tensor<128xf16, #blocked> to tensor<128xf32, #blocked>
  %1 = ttg.convert_layout %0 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
  tt.return %1 : tensor<128xf32, #blocked1>
}
```

位宽扩展逐元素进行，不改变元素的逻辑下标。可以先交换 `f16` 值，再由接收线程扩展为 `f32`，这样布局转换处理的数据更窄。实际输出为：

```mlir
tt.func public @extension(%arg0: tensor<128xf16, #blocked>) -> tensor<128xf32, #blocked1> {
  %0 = ttg.convert_layout %arg0 : tensor<128xf16, #blocked> -> tensor<128xf16, #blocked1>
  %1 = arith.extf %0 : tensor<128xf16, #blocked1> to tensor<128xf32, #blocked1>
  tt.return %1 : tensor<128xf32, #blocked1>
}
```

转换数量仍然是一条，原生 shared 分配从 512 字节下降为 256 字节。变化发生在转换的输入类型与临时存储需求上。

[`hoistConvertOnTopOfExtOrBroadcast`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp#L1351) 先在扩展或广播处停止反向切片，推导其输入所需编码，再估计新转换的成本：

```cpp
int64_t newCvtCost =
    getConvertCost(extOrBroadcastOp->getOperand(0), srcEncoding);
if (!isRematBeneficial(convertOp, slice, layout, newCvtCost))
  return false;
```

通过后，它在扩展之前插入转换，克隆扩展并接到新输入上，再重建后面的切片。旧扩展在清理中消失。

本例还有一个成本模型细节：第 5 节的估计把位宽至少取为 32，因此 `f16`、`f32` 转换分值都为 16384；扩展只是移动，没有额外复制。接受条件使用 `>=`，成本相等时仍允许这一改写。实际分配器按真实位宽计算容量，所以生成产物能显示出临时区减半。

同一函数也处理 broadcast 和 expand_dims：如果能在元素扩张前转换，就可能减少需要交换的值。其他前移分支处理循环内条件路径和 dot operand，分别利用条件执行范围及矩阵操作数布局；这些分支需要相应控制流和矩阵前置，本篇保留其在 Pass 中的位置。

## 7. 形状与循环边界怎样保持一致

### 7.1 传播的是元素对应关系

逐元素操作可以沿用输入编码，形状变换则要计算新编码。`inferDstEncoding` 对归约和维度扩展使用相配的规则：

| 操作 | 已知输入编码 | 推导结果 |
|---|---|---|
| 按轴 `d` 归约得到张量 | 父布局 A | `SliceEncoding(d,A)` |
| 在轴 `d` 扩展维度 | `SliceEncoding(d,A)` | 父布局 A |
| 交换逻辑轴 | 输入分布和轴顺序 | 按轴顺序变换后的分布 |

[ExpandDims 的推导](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L381) 检查 slice 中记录的轴是否与操作一致：

```cpp
static Attribute inferDstEncoding(triton::ExpandDimsOp op, Attribute encoding) {
  auto sliceEncoding = mlir::dyn_cast<triton::gpu::SliceEncodingAttr>(encoding);
  if (!sliceEncoding)
    return {};
  if (op.getAxis() != sliceEncoding.getDim())
    return {};
  return sliceEncoding.getParent();
}
```

这使布局传播能够穿过形状操作，同时维持原来的逻辑坐标关系。无法推导时返回空结果，这条候选传播路径就在此结束。

### 7.2 循环的初值、参数、yield 和结果

循环携带值在四个位置出现：进入循环的初值、region 参数、`yield` 操作数和循环结果。这些位置必须采用相容的类型和布局。

`loop.mlir` 的输入先把 A 转为 B，在循环中逐元素加一，最后再转回 A。`%arg0` 是输入数组，`%arg1` 是循环上界；完整函数为：

```mlir
tt.func public @loop(%arg0: tensor<128xi32, #blocked>, %arg1: i32) -> tensor<128xi32, #blocked> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %cst = arith.constant dense<1> : tensor<128xi32, #blocked1>
  %0 = ttg.convert_layout %arg0 : tensor<128xi32, #blocked> -> tensor<128xi32, #blocked1>
  %1 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %0) -> (tensor<128xi32, #blocked1>)  : i32 {
    %3 = arith.addi %arg3, %cst : tensor<128xi32, #blocked1>
    scf.yield %3 : tensor<128xi32, #blocked1>
  }
  %2 = ttg.convert_layout %1 : tensor<128xi32, #blocked1> -> tensor<128xi32, #blocked>
  tt.return %2 : tensor<128xi32, #blocked>
}
```

`propagateToUsers` 遇到 `scf.for` 的初值时，将候选传给对应 region 参数和循环结果；遇到 `yield` 时，再把候选传给对应结果和下一轮参数。工作队列继续传播，直到这些集合稳定。

改写时，`rewriteForOp` 同时修改初值引用、循环结果类型和 region 参数类型；循环体的加法与 `yield` 随之调整。实际输出为：

```mlir
tt.func public @loop(%arg0: tensor<128xi32, #blocked>, %arg1: i32) -> tensor<128xi32, #blocked> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %cst = arith.constant dense<1> : tensor<128xi32, #blocked>
  %0 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %arg0) -> (tensor<128xi32, #blocked>)  : i32 {
    %1 = arith.addi %arg3, %cst : tensor<128xi32, #blocked>
    scf.yield %1 : tensor<128xi32, #blocked>
  }
  tt.return %0 : tensor<128xi32, #blocked>
}
```

其中 `%arg3` 始终是当前轮累加值，下一轮从 `yield` 接续；初值仍为原输入 `%arg0`。两条边界转换消失，循环继续计算原来的逐元素累加。

前向布局传播已覆盖这些相连位置；反向切片另外设有自身的控制流限制，例如当前版本直接遇到 `scf.for` 结果时会停止该条重算尝试。不同处理阶段分别维护自己的适用范围。

## 8. 观察与局部修改

### 8.1 从正文对应的输入开始

[observe.py](../../../../../examples/triton/layout_propagation/observe.py)运行一次原生 `tritongpu-remove-layout-conversions`，保存完整前后 IR、差异和 shared 分配结果。表中的所有输入都有同名参考结果目录。

| 输入 | 对照重点 |
|---|---|
| [forward.mlir](../../../../../examples/triton/layout_propagation/forward.mlir) | 两次布局转换与两次 shuffle 被消除 |
| [boundary.mlir](../../../../../examples/triton/layout_propagation/boundary.mlir) | 保留 store 布局需求，移动一次转换 |
| [conflict.mlir](../../../../../examples/triton/layout_propagation/conflict.mlir) | 多候选的选择及出口处的转换 |
| [remat_range.mlir](../../../../../examples/triton/layout_propagation/remat_range.mlir) | 两份索引计算替代一次数据交换 |
| [cost_sin3.mlir](../../../../../examples/triton/layout_propagation/cost_sin3.mlir)、[cost_sin4.mlir](../../../../../examples/triton/layout_propagation/cost_sin4.mlir) | 一项条件改变重算决策 |
| [extension.mlir](../../../../../examples/triton/layout_propagation/extension.mlir) | 转换数量相同，临时区容量改变 |
| [loop.mlir](../../../../../examples/triton/layout_propagation/loop.mlir) | 循环携带值的类型与数据流一起改写 |

在 blog 根目录、课程 Triton 3.8.0 环境中运行主例：

```bash
python examples/triton/layout_propagation/observe.py \
  --input examples/triton/layout_propagation/forward.mlir \
  --output examples/triton/runs/layout_propagation/forward --lower
```

`--lower` 为 `forward`、`boundary` 两个指针输入的 kernel 继续生成优化前后的 LLVM IR 和 PTX。其余张量参数/返回值函数用于原生 IR 观察，运行时去掉 `--lower`。无需 GPU。

也可以直接运行原生 Pass：

```bash
../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/layout_propagation/remat_range.mlir \
  --tritongpu-remove-layout-conversions --verify-each
```

### 8.2 两道修改题

将输入副本保存到 `examples/triton/runs/layout_propagation/`，使用同一个观察入口：

```bash
python examples/triton/layout_propagation/observe.py \
  --input examples/triton/runs/layout_propagation/edited.mlir \
  --output examples/triton/runs/layout_propagation/edited-result
```

1. **改变旧计算的使用。** 从 `cost_sin4.mlir` 出发，只返回 B 结果，删除返回的 A 结果，并同步修改函数返回类型。预测转换是否保留、最终有几次 `sin`，再核对前后 IR 与 shared 分配。按第 5 节的规则重新计算增量成本。
2. **改变锚点进入队列的顺序。** 从 `conflict.mlir` 出发，只交换函数形参的排列顺序，保留 `%x`、`%y` 的名字、类型和所有使用。预测加法最终采用哪个编码，再检查转换数量与位置，并解释出口约束如何影响完整方案。

## 9. 版本与验证范围

正文使用 Triton **3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`**，全部例子运行原生 Pass 并验证 IR。各组 [report.json](../../../../../examples/triton/results/layout_propagation/forward/report.json)记录输入、命令、工具哈希、操作计数和 shared 分配；两组指针 kernel 另外离线生成 `sm_89` LLVM/PTX，没有重新执行其他 TTGIR 优化。

前向传播与重算的过程根据固定源码解释，工具保存的是完整 Pass 的前后产物。数值推演和布局坐标检查用于核对这些有限案例；本次未执行 GPU 数值或性能测量。shared 容量、转换和指令数描述编译结果，性能结论需要在同一工作负载与设备条件下测量。

本篇深入展开通用锚点传播、局部冲突、反向切片、重算成本与扩展前移。矩阵专用候选、dot operand 前移、复杂条件路径、跨 CTA 和目标特有策略仍需结合对应章节展开。
