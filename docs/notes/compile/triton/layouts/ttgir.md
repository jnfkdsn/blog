---
order: 10
title: TTGIR 与分布式值
---

# TTGIR 与分布式值

TTIR 已经说明一个 program 要读取哪些元素、完成什么块计算。GPU 执行时，这些元素由多个线程分别持有；一个操作能否直接执行，取决于它需要的数据是否已经在对应线程中。TTGIR 将这种分布写进 IR，使布局选择、通信和片上存储成为编译器可以处理的对象。

从 TTIR 到 TTGIR，变化可以分成三项：给块值增加 encoding，按新的类型重建操作，逐渐引入共享存储和目标实现。随后各个 Pass 继续优化这些安排。

## 1. 布局编码给块类型增加什么

考虑 `tensor<1024xf32>`。它有 1024 个逻辑位置，每个位置是 f32。引入一维 Blocked encoding 后，可以表示为：

```mlir
#blocked = #ttg.blocked<{
  sizePerThread = [1], threadsPerWarp = [32],
  warpsPerCTA = [4], order = [0]
}>
```

带布局的类型是 `tensor<1024xf32,#blocked>`。这里四个 warp 共 128 个线程，线程 t 取得下标 `t,t+128,...,t+896`。每线程持有八个逻辑值：

| 线程 | 线程局部各槽对应的逻辑下标 |
|---|---|
| 0 | 0、128、256、384、512、640、768、896 |
| 1 | 1、129、257、385、513、641、769、897 |
| 127 | 127、255、383、511、639、767、895、1023 |

这张表是类型编码到执行位置的联系。后续 lowering 可以据此把一个块 Value 转成每线程的八个标量，安排局部算术或通信。物理寄存器编号由更低层工具链分配；TTGIR 先描述线程局部值之间的组织关系。

## 2. 逐元素计算怎样在分布式值上成立

假设 x、y 和结果都采用上述布局，计算 `z=x+y`。线程 1 已持有 x[1] 与 y[1]，可以直接产生 z[1]；它再对 129、257 等位置重复同样过程。每个线程独立处理自己的元素，这条加法无需跨线程传值。

若 x 和 y 使用不同布局，线程 1 持有的第一个 x 元素可能对应逻辑下标 1，而它的第一个 y 元素对应下标 8。直接把两个本地槽相加会改变数学计算。因此操作对 operand/result encoding 有一致性或推导规则，转换过程必须先使对应逻辑位置能够配对。

TTGIR 中保留块级 `arith.addf` 正好表达了这项约束：数学上仍按相同逻辑坐标相加，布局同时说明这些坐标在哪。编译器可以调整持有关系，再保持相同的算术语义。

## 3. 初始布局从哪里来

入口 Pass 接收 TTIR 和启动配置，再为块值选择一份初始布局。对普通张量，`getDefaultBlockedEncoding` 先令 `sizePerThread` 各维为 1，令 `order` 从最后一维向前排列，再根据形状分配 lane 与 warp。源码中的这一步是：

```cpp
int rank = shape.size();
llvm::SmallVector<unsigned> order(rank);
std::iota(order.begin(), order.end(), 0);
std::reverse(order.begin(), order.end());
llvm::SmallVector<unsigned> sizePerThread(rank, 1);
```

对 `[4,32]`、4 个 warp，最后一维正好容纳 32 个 lane，四个 warp 继续沿行展开，得到 `threadsPerWarp=[1,32]`、`warpsPerCTA=[4,1]`。对 `[1024]`，唯一一维接纳全部 lane 和 warp，得到第 1 节的编码。形状更大时，每线程继续持有额外槽位。

这个选择只使用形状和执行配置。指针是否连续、是否对齐，要到地址分析与 Coalesce 才参与选择。这解释了后续为什么还有机会改进访存布局。

### 3.1 类型转换器与通用操作 Pattern

TTIR 转换 Pass 使用已经学过的 MLIR Dialect Conversion 框架。类型转换器为 tensor 类型建立 encoding；操作 pattern 用转换后的 operands 和 result types 重建 IR。

[TritonGPUConversion.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonToTritonGPU/TritonGPUConversion.cpp)注册类型转换。普通标量类型可保持原样，块类型根据形状、warp 配置等生成初始编码。对于没有特殊布局关系的操作，[TritonToTritonGPUPass.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp)中的 `GenericOpPattern` 有以下核心代码：

```cpp
SmallVector<Type> retTypes;
if (failed(this->getTypeConverter()->convertTypes(
        op->getResultTypes(), retTypes)))
  return failure();
rewriter.replaceOpWithNewOp<Op>(
    op, retTypes, adaptor.getOperands(), op->getAttrs());
```

`retTypes` 是加入编码后的结果类型；`adaptor.getOperands()` 提供已经转换的输入值。新操作继续使用原来的属性，但输入输出现在属于带布局的程序。

例如，输入文件中的加法函数为：

```mlir
  tt.func @add(%x: tensor<1024xf32>, %y: tensor<1024xf32>) -> tensor<1024xf32> {
    %r = arith.addf %x, %y : tensor<1024xf32>
    tt.return %r : tensor<1024xf32>
  }
```

只运行 `convert-triton-to-tritongpu`，采用 4 个 warp，实际得到：

```mlir
  tt.func @add(%arg0: tensor<1024xf32, #blocked>, %arg1: tensor<1024xf32, #blocked>) -> tensor<1024xf32, #blocked> {
    %0 = arith.addf %arg0, %arg1 : tensor<1024xf32, #blocked>
    tt.return %0 : tensor<1024xf32, #blocked>
  }
```

`#blocked` 就是第 1 节的一维编码。函数参数、加法结果和返回类型都接到同一份布局，因此没有新增布局转换。`arith.addf` 这个名字仍然存在：TTGIR 继续组合 Arith、SCF、Triton 和 TritonGPU 的操作，新增的执行信息主要出现在类型编码和专门的 GPU 操作上。

类型转换器提供新类型，pattern 创建采用新类型的操作，Dialect Conversion 框架接好新旧 SSA 值的使用关系。这与之前学习的 TypeConverter/ConversionPattern 分工一致。

## 4. 归约结果怎样接到返回类型

归约会减少维度。输入 `[4,32]` 逐行求和，输出只剩 `[4]`，但结果仍然由刚才参与计算的线程持有。Slice encoding 通过“删去父布局的一维”保留这项联系。

输入函数的完整计算为：

```mlir
  tt.func @row_sum(%x: tensor<4x32xf32>) -> tensor<4xf32> {
    %s = "tt.reduce"(%x) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) {axis = 1 : i32} : (tensor<4x32xf32>) -> tensor<4xf32>
    tt.return %s : tensor<4xf32>
  }
```

转换后的输入编码为：

```mlir
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
```

warp 0 处理第 0 行、warp 1 处理第 1 行，以此类推。输入值的 lane 坐标区分列，归约后删除列维，因此每个 warp 内的 lane 都对应同一行结果。结果采用 `#ttg.slice<{dim = 1, parent = #blocked1}>`。

实际转换后的整个函数是：

```mlir
  tt.func @row_sum(%arg0: tensor<4x32xf32, #blocked1>) -> tensor<4xf32, #blocked> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %2 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %2 : f32
    }) : (tensor<4x32xf32, #blocked1>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = ttg.convert_layout %0 : tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<4xf32, #blocked>
    tt.return %1 : tensor<4xf32, #blocked>
  }
```

其中有两条类型规则在协作：

- `TritonReducePattern` 用转换后的输入和原来的 `axis` 创建归约，结果编码由归约的类型推导产生，所以 `%0` 采用 Slice。
- 函数签名中的 `tensor<4xf32>` 经通用类型转换器变成一维 Blocked，因此返回端要求 `%1` 的类型。

这两个布局虽然都描述四个行和，线程持有关系却不同。Slice 中 warp 1 的所有 lane 对应行 1；一维 Blocked 在小形状 `[4]` 上，lane 的低两位决定行号，warp 之间重复持有。`convert_layout` 把同一组行和接到新的持有者。

### 4.1 源码如何产生这条转换

归约 pattern 的关键步骤是创建新操作、保留合并体，再替换旧结果：

```cpp
auto newReduce = triton::ReduceOp::create(
    rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis());
```

```cpp
auto &newCombineOp = newReduce.getCombineOp();
rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                           newCombineOp.end());
rewriter.replaceOp(op, newReduce.getResult());
```

标量合并体仍计算两个 f32 的和；布局变化发生在 region 外的块值上。返回端要求另一份编码时，转换框架调用类型转换器注册的目标物化回调：

```cpp
addTargetMaterialization([](OpBuilder &builder, RankedTensorType tensorType,
                            ValueRange inputs, Location loc) {
  auto cast =
      triton::gpu::ConvertLayoutOp::create(builder, loc, tensorType, inputs);
  return cast.getResult();
});
```

这里的 `tensorType` 是消费者要求的类型，`inputs` 是已经转换的生产者结果，于是回调创建了 `%1`。这一阶段先建立完整合法的连接，布局传播再考虑能否改变相邻操作的布局，从整体上减少转换。

### 4.2 增加维度的反向关系

`expand_dims` 从一维值恢复二维形状，需要输入采用结果布局对应的 Slice。例如，给行号增加列维之前，转换会将行号接到 `Slice(dim=1,parent=二维结果布局)`，再创建 `tt.expand_dims`。随后 broadcast 将单列行号扩展到所有列。

配套输入中的 `row_indices` 保存了这个过程，包括入口转换产生的布局适配。输入/输出形状和类型推导约束共同决定这些连接；具体线程坐标在下一篇 [Blocked 与 Slice](./blocked_slice.md)继续推演。

## 5. 初始布局如何成为优化的起点

先给整个程序一份合法编码，后续 Pass 才能讨论替代方案。初始布局通常没有利用所有地址性质，也没有完全适配矩阵指令。

```text
TTIR 块类型
   ↓ 类型与操作转换
合法的初始 TTGIR
   ↓ Coalesce
根据地址连续性安排访存布局
   ↓ 矩阵相关变换
为 dot 选择目标片段与存储形式
   ↓ 布局传播与转换消除
协调生产者和消费者，减少通信
```

这些是重要职责的先后联系；真实后端会在它们之间加入其他 Pass，并重复整理 IR。具体注册顺序见[阶段交接](../frontend/pipelines.md)。

假设某个 load 沿列访问，而最终 store 沿行写出。Coalesce 可能给读取结果选择更适合其地址的布局，消费方则需要另一种布局。`ttg.convert_layout` 将两个持有关系连接起来，随后布局传播会尝试调整中间计算，让转换移动或消失。

## 6. 布局转换具体改变了什么

用四个线程、每线程两个槽的简化模型理解：

```text
源布局：线程0=[0,1]  线程1=[2,3]  线程2=[4,5]  线程3=[6,7]
目标：  线程0=[0,4]  线程1=[1,5]  线程2=[2,6]  线程3=[3,7]
```

目标线程 1 的第二个槽需要逻辑元素 5，源值在线程 2 的第二个槽。因此转换要让这份数值到达新的持有者。元素 5 的含义保持不变，变化的是线程与槽位。

真实实现按通信范围选择：局部槽重排可以只重新组织 SSA 标量；同 warp 内可能使用 shuffle；跨 warp 通常要借助 shared 和同步。随后[布局转换](./conversions.md)会把这项对应关系接到具体通信过程。

## 7. 值与 shared 存储对象

带 encoding 的 tensor 表示分布式值；`!ttg.memdesc` 表示可访问的片上存储及其布局。两者在矩阵路径中常这样衔接：

```text
global load 的分布式 tensor
   → local_alloc / local_store
shared 中的 memdesc
   → local_load
适合矩阵指令的分布式 tensor
```

memdesc 有存储身份，所以切片、别名和生命周期会影响后续读取。分布式 tensor 则通过 SSA 记录值的产生与使用。同步分析需要知道哪条操作读写 shared 对象，布局分析需要知道 local_load 的结果由哪些线程持有。

当软件流水同时准备多个 K 块时，shared 对象还会扩展成多个缓冲槽。这些对象已经超出了“给 tensor 加一个属性”的范围，也说明 TTGIR 能承载越来越具体的执行结构。

## 8. 观察初始转换与后续优化

[输入文件](../../../../../examples/triton/initial_layout/input.mlir)包含加法、行归约和行号广播三个函数。[观察脚本](../../../../../examples/triton/initial_layout/observe.py)只运行入口转换，分别保存 4 个 warp 与 1 个 warp 的结果；默认输出位于 `examples/triton/runs/initial_layout/`。从 blog 根目录使用 Triton 3.8.0 环境运行：

```bash
python examples/triton/initial_layout/observe.py
```

对照 [4-warp 结果](../../../../../examples/triton/results/initial_layout/warps4.mlir)，可以在一份文件中找到默认 Blocked、归约的 Slice 和返回端的适配。后续 Pass 的变化见[阶段交接](../frontend/pipelines.md)。

1. 预测一维 1024 元素改用 1 个 warp 后，线程 5 持有的前四个下标。再打开 `warps1.mlir` 核对编码。
2. 复制输入文件，将 `row_sum` 改为沿 `axis=0` 求和，并将结果及返回类型改成 `tensor<32xf32>`。用 `--input` 指定新文件，观察归约结果的 Slice 维度、父布局及返回端转换。

函数的张量参数用于单独观察类型转换。完整设备 kernel 使用指针参数、load/store 与启动网格；本例执行的是编译器 Pass，没有执行 GPU 数值计算。

下一篇进一步推导[Blocked 与 Slice 的元素分布](./blocked_slice.md)。
