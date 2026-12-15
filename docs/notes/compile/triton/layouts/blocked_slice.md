---
order: 20
title: Blocked 与 Slice 布局的元素分布
---

# Blocked 与 Slice 布局的元素分布

Blocked 布局分层安排元素：先在线程内部铺一小块，再让一个 warp 的 lane 铺开，最后让多个 warp 铺开。若逻辑张量更大，这个基本分布继续重复。读懂这些层次，就可以从编码算出一个元素由谁持有。

分布式布局可以看作一张对应表：输入是 `(warp, lane, slot)`，输出是逻辑张量坐标。`slot` 是一个线程内部持有的第几个值。把形状与 encoding 放在一起，才能确定这张表。

## 1. 四组参数

`sizePerThread` 给出每线程在各维上的基本元素数，`threadsPerWarp` 给出 lane 在各维的分解，`warpsPerCTA` 给出 warp 的分解，`order` 指定铺排时优先变化的维度。三组大小逐维相乘得到一次基本覆盖的形状。

设二维编码为：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 1], order = [1, 0]}>
```

每线程有一行两列；一个 warp 覆盖四行十六列；两个 warp 覆盖八行十六列。假设逻辑块恰为 `[8,16]`，每个元素恰有一个持有位置。

## 2. 完整推一次坐标

order `[1,0]` 让列方向先变化。lane 分解为 `lane_row=lane//8`、`lane_col=lane%8`；warp 分解为 `warp_row=warp`。线程内槽 r 为 0 或 1。

```text
row = warp*4 + lane//8
col = (lane%8)*2 + r
```

warp 1、lane 10 的两个位置为 `(5,4)` 和 `(5,5)`。反过来找 `(5,5)`：warp=1，lane_row=1，lane_col=2，因此 lane=10，r=1。

相邻 lane 的列起点相差 2，每个线程读取连续两个元素。一个 warp 的前八个 lane 合起来覆盖一行的 16 个元素。这同时说明了每线程向量访问与跨线程合并访问的关系。

### 2.1 从元素反求执行位置

正向公式告诉我们某个线程有什么；反向公式告诉消费者应去哪里取值。对这个恰好覆盖 `[8,16]` 的布局，逻辑位置 `(i,j)` 的持有者为：

```text
warp = i // 4
lane = (i % 4)*8 + j//2
slot = j % 2
```

例如 `(6,9)` 位于 warp 1、lane 20、slot 1。先用行除以每 warp 的四行找到 warp，再用剩余行和列中的二元素组找到 lane，最后用列的最低位找到局部槽。

两套公式互为核对：将 `(warp,lane,slot)` 代入正向公式，应回到 `(i,j)`。这也是布局测试的重要方法，可以枚举小形状检查覆盖、重复和遗漏。

### 2.2 改变参数如何改变访问

保持每 warp 32 个 lane，将 threadsPerWarp 改为 `[8,4]`，其余条件不变。一个 warp 的基本覆盖从 `[4,16]` 变为 `[8,8]`，更多 lane 被用来沿行方向展开。同一行连续地址由更少 lane 参与，而相邻行同时被覆盖。

对保持不变的逻辑形状 `[8,16]`，单个 warp 已覆盖全部八行，还需要用额外局部槽覆盖右半边八列。第二个 warp 与第一个 warp 持有重复值。原生布局计算得到：

```text
row = lane // 4
col = 2*(lane % 4) + (slot % 2) + 8*(slot // 2)
slot = 0,1,2,3；warp = 0,1，两份副本
```

所以改变 threadsPerWarp 后，需要重新结合 shape 计算覆盖与副本；基本块 `[16,8]` 不直接等于逻辑张量 `[8,16]`。

若输入行步长很大，这会把 warp 访问分散到更多地址区间；若连续方向恰好沿第 0 维，另一种 order 和分解可能更适合。布局参数因此直接控制访存与归约通信，不能仅根据张量形状选择。

## 3. 覆盖更大的形状

若逻辑形状变成 `[8,32]`，基本覆盖仍是 `[8,16]`。每线程还要持有下一组列，即在原列位置加 16。warp 1、lane 10 因而拥有 `(5,4),(5,5),(5,20),(5,21)`。

反过来，形状缩为 `[4,16]` 时，warp 0 已覆盖全部逻辑位置。warp 1 与它持有同样的值，行公式变成 `row=lane//8`，不再包含 `warp*4`。全局 store 的 lowering 根据副本关系选择写入者。

原生编码计算的结果如下。前三行都使用同一个 Blocked 属性，只有形状变化：

| 逻辑形状 | 每线程局部槽 | 所有线程的槽总数 | 每个逻辑元素的副本数 |
|---|---:|---:|---:|
| `[8,16]` | 2 | 128 | 1 |
| `[8,32]` | 4 | 256 | 1 |
| `[4,16]` | 2 | 128 | 2 |

`sizePerThread=[1,2]` 描述基本铺排，因此实际局部槽可以大于 2。大形状增加每线程工作，小形状可能让线程持有副本。这两个方向都会影响后续算术与访存的实现。

## 4. Slice 保留父布局的投影

行号只有 `[8]`，但要和 `[1,16]` 的列号组合成二维地址。行号的布局应该与最终二维布局兼容：沿列方向的多个线程都需要同一个行号。

SliceLayout 删除父布局的某一逻辑维度，保留其余坐标的映射。对上面的二维布局删除列维，所有属于同一行的 lane 都持有同一个行号。将该值 expand_dims 再广播后，就能恢复与父布局一致的二维对应。

归约也会产生类似投影。沿列归约得到一行一个结果时，输出布局由输入布局在剩余轴上的关系决定，再选择需要参与后续操作的线程副本。

### 4.1 逐个坐标求投影

沿列维归约 `[8,16]` 后，输出只剩行坐标。原布局中 warp 1 的 lane 8 到 15 都属于第 5 行，所以它们的输出位置均映射到行 5。原来每线程两个列槽也失去了区分意义。Slice 会去掉这种重复的局部槽，所以每线程最终只有一个行结果槽；跨 lane 的副本则仍然保留。

```text
父布局位置                 删除列维后的逻辑位置
(warp1,lane8,slot0) → (5,0)       → 5
(warp1,lane9,slot1) → (5,3)       → 5
(warp1,lane15,slot1)→ (5,15)      → 5
```

这表示布局允许多处持有同一个逻辑结果。归约实现需要先把该行各部分合并，才能给出这个结果；Slice 编码只描述结果对应关系，不会自己执行合并。

将结果重新 `expand_dims` 并广播回 `[8,16]` 时，第 5 行所有列都需要同一个数。这种父子布局关系可以让后续归一化直接使用已经分布好的行结果。最终 store 一个行结果时，lowering 会结合副本关系选择写入者，避免让所有副本重复写同一位置。

### 4.2 归约、增加维度与广播的完整连接

使用上面的 `#blocked`，原生工具接受下面的函数。它先求每行的和，再把该行和广播到原行的所有列：

```mlir
  tt.func @broadcast_sum(%arg0: tensor<8x16xf32, #blocked>) -> tensor<8x16xf32, #blocked> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %3 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %3 : f32
    }) : (tensor<8x16xf32, #blocked>) -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8x1xf32, #blocked>
    %2 = tt.broadcast %1 : tensor<8x1xf32, #blocked> -> tensor<8x16xf32, #blocked>
    tt.return %2 : tensor<8x16xf32, #blocked>
  }
```

以第 5 行为例，warp 1 的 lane 8–15 各持有两个输入元素。这八个 lane 合计覆盖 16 列，归约必须将各自部分结果合并。完成后，它们都可取得第 5 行的和；Slice 的每线程一个槽正好表达这个值。

`expand_dims` 给这个结果增加长度为 1 的列维。`broadcast` 再令所有列读取该行和，恢复每线程两个槽。这两步只复用现有行结果；归约中交换、合并数据的工作由 `tt.reduce` 的 lowering 完成。

## 5. 从编码到实际映射

`BlockedEncodingAttr::toLinearLayout` 先组合线程内槽、lane 和 warp 三层基本分布，再结合形状处理扩展与副本：

```cpp
LinearLayout ctaLayout =
    identityStandardND(S("register"), getSizePerThread(), order) *
    identityStandardND(S("lane"), getThreadsPerWarp(), order) *
    identityStandardND(S("warp"), getWarpsPerCTA(), order);

return combineCtaCgaWithShape(ctaLayout, getCGALayout(), shape);
```

三层的大小正好对应第 1 节的三个数组。`combineCtaCgaWithShape` 使组合后的映射覆盖给定形状，于是产生第 3 节的大形状额外槽与小形状副本。

Slice 先在删除的维度插回长度 1，求父布局在这个形状上的映射，再删除该维：

```cpp
SmallVector<int64_t> parentShape(shape);
parentShape.insert(parentShape.begin() + getDim(), 1);
LinearLayout parentLL = triton::gpu::toLinearLayout(parentShape, getParent());

auto sliceLL = removeStandardDim(parentLL, getDim());
```

对于行结果 `[8]`，插回列维后是 `[8,1]`。那些只改变列坐标的线程内槽现在没有作用，接下来的实现会删除它们，因此得到每线程一个槽、每行八个 lane 副本。完整的位映射与组合运算在 [Linear Layout](./linear.md)展开。

源码见固定版本的 [LinearLayoutConversions.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L975)；[Gluon 布局教程](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/gluon/02-layouts.py)展示 `SliceLayout(dim,parent)` 的使用方式。

## 6. 观察与修改

[观察脚本](../../../../../examples/triton/blocked_slice/observe.py)调用 Triton 的原生 C++ 布局转换，再枚举每个 `(slot,lane,warp)` 的坐标；同时验证上面的归约与广播函数。默认写入 `examples/triton/runs/blocked_slice/`，参考结果见 [report.json](../../../../../examples/triton/results/blocked_slice/report.json)。从 blog 根目录运行：

```bash
python examples/triton/blocked_slice/observe.py
python examples/triton/blocked_slice/observe.py --threads 8 4 --output examples/triton/runs/blocked_slice_8x4
```

每份 CSV 的前四列是执行位置，后面的 `dim0/dim1` 是逻辑坐标。`rows.csv` 对应删除列维，`columns.csv` 对应删除行维。

1. 先求 warp 0、lane 31 在 `[8,16]` 中的两个坐标，再找 `(6,9)` 的持有位置，对照 `exact.csv`。把形状扩大后的局部槽也纳入考虑，求 `[8,32]` 中该线程的全部坐标。
2. 删除行维后，`columns.csv` 中逻辑列 9 出现在哪些 lane、warp 和 slot？先根据父布局列公式推导，再比较删除列维的 `rows.csv`，解释为什么一个 Slice 每线程有两个槽，另一个只有一个槽。

这些结果来自原生布局映射和 IR 验证，没有测量 GPU 通信耗时。分布关系决定每条操作需要什么数据；实际通信方式继续由[布局转换](./conversions.md)解释。
