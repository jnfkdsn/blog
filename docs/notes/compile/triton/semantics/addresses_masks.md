---
order: 20
title: 地址、掩码与边界访问
---

# 地址、掩码与边界访问

块值描述一个 program 要处理哪些逻辑位置，访存操作把这些位置接到实际存储。一次读取包含三部分：**指针决定从哪里取数，mask 决定哪些位置读取，other 决定其余位置拿什么继续计算。** 元素类型再决定每次读取的数据大小。

这三部分分别回答不同的问题。一个地址可能落在物理分配范围内，却属于张量行末的填充；一次安全的尾部读取，也可能因为填充值不适合归约而算错。先写清位置和算法含义，再建立地址与 mask，后续向量化才能在这些约束下选择访存指令。

## 1. 从张量坐标到元素地址

二维张量的逻辑形状是 `[M,N]`，行列步长为 `s0,s1`，基址为 `x`。位置 `(i,j)` 对应：

$$
\mathrm{element\_offset}=i\,s_0+j\,s_1.
$$

步长以元素为单位。FP32 的字节地址再乘 4，FP16 再乘 2。指针加法 `x + offset` 按指针的元素类型完成这层换算。

```python
i = row0 + tl.arange(0, 2)[:, None]
j = col0 + tl.arange(0, 4)[None, :]
p = x + i * s0 + j * s1
ok = (i < M) & (j < N)
v = tl.load(p, mask=ok, other=0.)
```

这里处理一个 `[2,4]` 块，假设块起点非负。两组下标广播后，`p`、`ok`、`v` 都有八个逻辑位置。若算法允许负起点，还要把 `i>=0`、`j>=0` 加入有效性条件。

### 1.1 有填充的行尾块

令逻辑输入为 `3×5`，步长 `[8,1]`，当前块从 `(2,4)` 开始。每行物理跨度是八个元素，只有前五个属于张量。

```text
行索引：[[2],[3]]        列索引：[[4,5,6,7]]
偏移：  [[20,21,22,23], [28,29,30,31]]
mask：  [[ T, F, F, F], [ F, F, F, F]]
```

唯一有效位置是逻辑 `(2,4)`，从 `x+20` 读取；FP32 的字节偏移为 80。偏移 21–23 即使处于分配内，也属于行末填充，算法应排除；偏移 28–31 已越过这三行分配，mask 阻止相应访问。

若物理存储按顺序填入 `0…23`，输出块为：

```text
[[20, 0, 0, 0],
 [ 0, 0, 0, 0]]
```

这里把八个结果都写到一个独立的、长度为 8 的输出中。输入只有一个有效位置，输出却有八个合法位置，所以 load 与 store 可以采用不同的 mask。

### 1.2 视图改变的是地址映射

把这份逻辑输入转置成 `5×3` 视图，步长成为 `[1,8]`，底层存储保持。视图位置 `(4,2)` 的偏移是 `4*1+2*8=20`，对应原来的 `(2,4)`。

同一段 kernel 传入新形状和新步长，就能读取这个视图。若只改形状仍传 `[8,1]`，它会计算另一个地址。逻辑 shape、物理 stride 和块 shape 因而需要分别跟踪：它们分别定义问题范围、存储对应和一个 program 的处理范围。

## 2. mask 与 other 怎样进入 IR

对于指针块，前端先把 mask、other 广播到与指针相容的形状，再把 other 转为被读取的元素类型。[`semantic.load`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L1002)中有这样的处理：

```python
if ptr.type.is_block():
    if mask is not None:
        ptr, mask = self.broadcast_impl_value(ptr, mask)
    if other is not None:
        ptr, other = self.broadcast_impl_value(ptr, other)
```

随后按是否提供 mask，创建普通 load 或 masked load。前面的二维尾块实际生成以下片段：

```mlir
%21 = tt.broadcast %18 : tensor<2x1xi1> -> tensor<2x4xi1>
%22 = tt.broadcast %20 : tensor<1x4xi1> -> tensor<2x4xi1>
%23 = arith.andi %21, %22 : tensor<2x4xi1>
%24 = tt.load %16, %23, %cst_0 : tensor<2x4x!tt.ptr<f32>>
```

`%18` 检查行号，`%20` 检查列号；广播后逐位置相与，得到 `%23`。`%16` 是相同形状的指针块，`%cst_0` 是 FP32 零块。load 的每个结果位置都有明确来源：有效时从指针读取，无效时采用零。[完整 TTIR](../../../../../examples/triton/results/address_semantics/tile_tail/kernel.ttir.txt)

### 2.1 填充值还要符合后续计算

尾部值会继续参与块运算。例如五个全负数求最大值，块补到八个位置：

| 后续运算 | 常见尾部填充值 | 它起到的作用 |
|---|---|---|
| 求和 | 0 | 不增加总和 |
| 求最大值 | `-inf` | 不压过有效最大值 |
| 求最小值 | `+inf` | 不压过有效最小值 |
| 逐元素输出 | 按输出契约选择 | 对应位置可能在最终 store 被 mask 掉 |

把全负最大值的尾部填为 0，会让结果错误地变成 0。省略 other 时，被 mask 掉的位置的值未指定；后续如果要使用这些位置，应给出适当填充值。

mask 也与数据本身的 NaN 分开。如果有效输入就是 NaN，load 会读取它；other 只替代被 mask 掉的位置。配套设备检查加载 `[NaN,-2,-3]` 到八个位置，实际得到 `[NaN,-2,-3,0,0,0,0,0]`。NaN 后续怎样参与 max 等算术，取决于该操作的数值契约。

## 3. 条件选择与条件访问

`tl.where(condition,x,y)` 在已经求出的两组值之间选择。要让某些位置不读取，应把条件交给 `tl.load`。

下面两段源码外观接近，访问行为不同：

```python
# A：先读取，再选择
v = tl.where(j < N, tl.load(x + j), 0.)

# B：只读取有效位置
v = tl.load(x + j, mask=j < N, other=0.)
```

A 的实际 TTIR 是：

```mlir
%5 = tt.load %4 : tensor<8x!tt.ptr<f32>>
%6 = arith.select %2, %5, %cst : tensor<8xi1>, tensor<8xf32>
```

B 的对应操作是：

```mlir
%5 = tt.load %4, %2, %cst : tensor<8x!tt.ptr<f32>>
```

A 的 load 没有收到 `%2` 这个条件，需要八个地址都可读。B 把条件作为 load 的操作数，能够安全处理只有 N 个有效元素的输入。即使某个后续优化能在特定情形整理选择与访问，源码的有效访问仍应按照 load 契约编写。[两份实际产物](../../../../../examples/triton/results/address_semantics/where/kernel.ttir.txt) · [masked load](../../../../../examples/triton/results/address_semantics/masked/kernel.ttir.txt)

## 4. 邻域运算的输入和输出范围

邻域计算的每个输出依赖多个输入位置，要逐项推导范围。设输入有 N 个元素，计算间隔为 2 的差值。

### 4.1 只输出完整邻域

定义 `y[j]=x[j+2]-x[j]`，只保留 `0≤j<N-2`。这时两个输入和输出都使用这个域：

```python
j = tl.arange(0, 8)
a = tl.load(x + j, mask=j < N - 2, other=0.)
b = tl.load(x + j + 2, mask=j < N - 2, other=0.)
tl.store(out + j, b - a, mask=j < N - 2)
```

这里的单块例子处理 `1≤N≤8`。当 N 为 1 或 2 时，完整邻域个数为 0，所有访问与写入都被关闭。更长输入可以加 program 起点或循环，仍按每个全局下标检查。

### 4.2 保留全部输出，边界外补零

如果算法要求 N 个输出，并约定越过右边界的邻居为 0，输入与输出条件就不同：

```python
j = tl.arange(0, 8)
a = tl.load(x + j, mask=j < N, other=0.)
b = tl.load(x + j + 2, mask=j + 2 < N, other=0.)
tl.store(out + j, b - a, mask=j < N)
```

取 `x=[1,2,3,4,5]`，两种定义分别得到：

```text
完整邻域：   [2,2,2]
边界外补零： [2,2,2,-4,-5]
```

差别由输出定义产生。仅给 store 加条件，无法保护前面已发起的 load；仅把两份 load 的条件设成相同，也可能丢掉应参与边界计算的中心值。

## 5. 访问契约怎样约束优化

编译器会根据地址公式推导连续性和对齐，再考虑一个线程是否能一次读取多个值。例如四个连续 FP32 元素构成 16 字节：起点需要满足相应对齐，四个位置还需要能由同一个谓词控制。

如果四个位置中只有前两个有效，一条四元素访问配 true 会访问多余位置，配 false 则漏掉前两个。lowering 可以把这组访问拆小，让每条指令准确表达有效性。已经完成的[全局访存章节](../codegen/load_store.md)用真实 TTGIR/PTX 分别展示四元素、两元素和标量访问。

`tl.multiple_of` 一类提示将调用契约中的事实交给分析。例如，只有证明某个偏移总是 4 的倍数，才能提供对应事实。提示不会在设备上替你检查并修正地址；后续优化会按这个前提选择访问方式。

### 5.1 三种地址表达的分工

| 形式 | 显式提供的信息 | 边界表达 |
|---|---|---|
| 标量指针/指针块 | 每个元素的具体地址 | `mask` 与 `other` |
| `make_block_ptr` | 基址、shape、strides、块偏移与块形状 | `boundary_check` 与 `padding_option` |
| tensor descriptor | 符合描述符契约的形状、步长与块信息 | 描述符操作的边界/填充约定 |

指针块适合任意逐元素索引；结构化表示让编译器保留整个块的地址规律。Triton 3.8.0 的 `make_block_ptr` 已标记 deprecated，阅读旧代码时仍会遇到。描述符有自己的对齐和目标约束，现代硬件上的搬运实现放在[描述符章节](../backends/descriptors.md)。

## 6. 观察与修改

[观察脚本](../../../../../examples/triton/address_semantics/observe.py)保存五份程序的真实编译结果：二维尾块、where 后选择、masked load、两种邻域边界。运行：

```bash
python examples/triton/address_semantics/observe.py
```

临时结果在 `examples/triton/runs/address_semantics/`。先看 `where` 和 `masked` 的 `tt.load` 操作数，再看 `tile_tail` 如何将行列条件广播到二维块。添加 `--check` 会在匹配的 SM89 GPU 检查带步长输入、转置视图、邻域边界和有效 NaN；where 反例只编译。

1. 将两种邻域定义中的距离从 2 改为 3，同步修改有效域和检查器中的期望。对 N=2、5、8，先写出输出长度和值，再运行设备检查。
2. 保持尾块形状 `[2,4]`，将测试起点从 `(2,4)` 改为 `(1,3)`。对逻辑 `3×5`、步长 `[8,1]` 的输入写出八个偏移与 mask，再修改观察脚本核对输出。

## 7. 版本与验证范围

固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`、SM89。五份程序离线编译；两个视图、八组邻域边界和一组 NaN/other 的 GPU 检查共十一组，结果见[记录](../../../../../examples/triton/results/address_semantics/report.json)。本篇未测性能，越界 where 反例未启动。普通访存、原子操作与异步复制具有各自的同步要求；后两者在对应章节展开。
