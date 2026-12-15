---
order: 50
title: 不规则访存的分析与 Lowering
---

# 不规则访存的分析与 Lowering

索引张量把一部分地址决定推迟到了运行时。编译器知道某个 program 处理哪些输出，却可能要等 GPU 读出索引，才能知道输入在哪里。优化的关键是保留仍然可证明的结构：索引表本身可能连续，选中的整行也可能连续，只有某一层映射需要动态决定。

这一章分别追踪两条路径。`tl.load(X + index)` 在全局内存中间接寻址；`tl.gather(value, index, axis)` 在已经取得的块值中重新选元素。前者主要影响地址分析与访存指令，后者还需要根据线程布局选择寄存器、shuffle 或 shared 通信。

## 1. 三类地址关系与两种优化空间

### 1.1 连续、逐元素间接与整行间接

设 f32 元素占四字节，p 是输出行，d 是行内列号：

| 访问方式 | 元素地址 | 编译时仍可掌握的信息 |
|---|---|---|
| 连续读取 | `base+i` | 相邻 i 对应相邻元素 |
| 逐元素间接 | `base+index[i]` | index 表的读取位置连续；读出的值取决于运行时 |
| 整行间接 | `base+rows[p]*D+d` | rows[p] 动态；固定 p 后，相邻 d 仍对应相邻元素 |

一个地址中有动态量，仍然可以有静态规律。例如 D=512，任意合法整数行号乘 D 后，行首元素偏移都是 512 的倍数。只要基地址满足 16B 对齐，行首也满足；`d=0..511` 又提供连续的列方向。因此编译器可以给一条随机选中的行使用宽访存。

逐元素间接读取则需要更强的事实。即使这次 index 恰好等于 `[0,1,2,...]`，读取代码若允许任意索引，编译器就要生成对全部合法输入都正确的实现。运行时数据改变主要影响缓存与访问事务，编译期证明决定能否合并成一条向量指令。

### 1.2 改写访问与改变输入组织

处理不规则访问有两个层面的选择：

- 编译器利用可证明的连续性、对齐、重复值和布局，选择每个线程持有哪些值以及怎样发出访问。
- 算法先排序、分桶或打包数据，创造更多连续访问，再把结果恢复到原顺序。

后一种需要额外索引、读写和阶段启动。如果打包后的行会被多次复用，这笔成本可能摊薄；如果只取少量元素做一次轻计算，直接间接访问可能更合适。MoE 在这两种选择之间作取舍时，要同时算分发和专家计算的成本。

## 2. 从 Triton 到真实 TTIR

### 2.1 两次 load 中间有一条地址依赖

配套[间接读取 kernel](../../../../../examples/triton/irregular/indirect.py)每个 program 处理 512 个输出：

```python
i = tl.program_id(0) * B + tl.arange(0, B)
j = tl.load(Index + i, i < N, other=0)
v = tl.load(X + j.to(tl.int64), i < N, other=0)
tl.store(Y + i, v, i < N)
```

本次 N=8192 的[真实 TTIR](../../../../../examples/triton/results/irregular/indirect/indirect/kernel.ttir)包含下面的核心链，摘录移除了位置标记：

```mlir
%j_7 = tt.load %j_5, %j_6, %cst : tensor<512x!tt.ptr<i32>>
%v_8 = arith.extsi %j_7 : tensor<512xi32> to tensor<512xi64>
%v_9 = tt.splat %X : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
%v_10 = tt.addptr %v_9, %v_8 : tensor<512x!tt.ptr<f32>>, tensor<512xi64>
%v_11 = tt.load %v_10, %j_6, %v : tensor<512x!tt.ptr<f32>>
```

第一条 load 读取索引，第二条 load 的指针由索引扩展成 64 位后计算。`tt.addptr` 使用所指元素的单位；最终 lowering 再把 f32 元素偏移落实为字节地址。这里保留了运行时的数据依赖，源码中也没有 `tt.gather`。

### 2.2 AxisInfo 在读取索引时失去了什么

AxisInfo 跟踪连续性 contiguity、整除性 divisibility 和重复性 constancy。固定版本的 `LoadOpAxisInfoVisitor` 对读出的值执行：

```cpp
contiguity.push_back(1);
divisibility.push_back(1);
constancy.push_back(
    gcd(ptrInfo.getConstancy(d),
        maskInfo.has_value() ? maskInfo->getConstancy(d) : 0));
```

读取位置连续，只能证明地址关系；存储在连续位置的整数仍可任意排列。因此 load 结果的连续性和整除性从 1 起步。若多个位置通过同样的 mask 读取同一地址，重复性可以继续传播。[AxisInfo 源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L577)

后续 `extsi`、乘法、加法继续传播这些事实。对于逐元素 j，每个分量都来自一次独立的动态选择；对于整行 r，r 被广播后与连续 d 相加，可以重新建立列方向的连续地址。原理是对表达式作保守推导，完整规则见[AxisInfo 章](../analysis/axis_info.md)。

## 3. Coalesce 的布局决定与指令宽度

### 3.1 真实 Pass 前后

实验将上述 TTIR 转换为初始 TTGIR，然后单独运行 Coalesce。两份文件保存了同一输入的直接前后变化：

- [初始 TTGIR](../../../../../examples/triton/results/irregular/indirect/indirect/before_coalesce.mlir)
- [Coalesce 输出](../../../../../examples/triton/results/irregular/indirect/indirect/after_coalesce.mlir)

初始布局每线程的连续分组为 1，Coalesce 新建了分组为 4 的布局：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32],
                       warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32],
                        warpsPerCTA = [4], order = [0]}>
```

索引表 load、间接数据 load 和输出 store 都换到 `#blocked1`。以间接数据 load 为例，原操作是：

```mlir
%12 = tt.load %11, %7, %cst : tensor<512x!tt.ptr<f32>, #blocked>
```

变换后，地址、mask 和 other 一起转换，结果再接回原布局：

```mlir
%16 = ttg.convert_layout %15 : tensor<512x!tt.ptr<f32>, #blocked>
                           -> tensor<512x!tt.ptr<f32>, #blocked1>
%17 = ttg.convert_layout %7 : tensor<512xi1, #blocked>
                          -> tensor<512xi1, #blocked1>
%18 = ttg.convert_layout %cst : tensor<512xf32, #blocked>
                            -> tensor<512xf32, #blocked1>
%19 = tt.load %16, %17, %18 : tensor<512x!tt.ptr<f32>, #blocked1>
%20 = ttg.convert_layout %19 : tensor<512xf32, #blocked1>
                           -> tensor<512xf32, #blocked>
```

这段输出看起来也给间接 load 分配了每线程四个值。其原因是 `buildCoalescedEncoding` 会收集相同形状、相同 order 的依赖访存，使用其中较大的每线程分组；这个一维计算同时包含连续的索引读取和输出写入。[布局协调源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp#L40)

布局回答“哪四个逻辑元素归这个线程”。下一步还要检查它们的实际地址，才能决定使用几条访存指令。

### 3.2 Load lowering 再检查地址事实

NVIDIA load lowering 先根据地址连续性和元素位宽计算 vec：

```cpp
auto contiguity = getContiguity(ptr);
auto pointeeBitWidth = triton::getPointeeBitWidth(tensorTy);
return std::min<unsigned>(128 / pointeeBitWidth, contiguity);
```

若存在 mask，还用 mask alignment 收紧 vec。对 f32，128 位给出最多四个元素的上限；地址连续性只有 1 时，最终仍逐个读取。[宽度判断](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L94)

本次完整 pipeline 的实际 PTX 是：

```ptx
@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
@%p1 ld.global.b32 { %r6 }, [ %rd2 + 0 ];
@%p1 ld.global.b32 { %r7 }, [ %rd3 + 0 ];
@%p1 ld.global.b32 { %r8 }, [ %rd4 + 0 ];
@%p1 ld.global.b32 { %r9 }, [ %rd5 + 0 ];
```

第一条一次读取四个索引；后四条分别读取索引指定的数据。Ada SASS 对应一条 `LDG.E.128` 和四条 `LDG.E`。这把同一线程的四个值，与四个地址能否合成一条指令，分别落实到了布局和 lowering。

## 4. 随机选择整行仍然可以向量化

整行 kernel 使用一个 program 处理一行：

```python
p = tl.program_id(0)
r = tl.load(Index + p).to(tl.int64)
d = tl.arange(0, B)
v = tl.load(X + r * D + d, d < D, other=0)
tl.store(Y + p * D + d, v, d < D)
```

D=512 时，r 的值未知，但 `r*512+d` 沿 d 连续。实际得到：

```ptx
ld.global.b32 { %r1 }, [ %rd1 + 0 ];
@%p1 ld.global.v4.b32 { %r3, %r4, %r5, %r6 }, [ %rd2 + 0 ];
```

第一条取行号，第二条宽 load 取行内数据。每行被选中的顺序不规则，不妨碍一行内部按连续布局读取。将 D 改为 37 后，本次特化改用标量 load：行首对齐、每线程元素数和尾部 mask 都与 D=512 不同，不能把这一组同时变化的结果单独归因于某一项。

| 实现 | global load 的实际 PTX | shared 字节 |
|---|---|---:|
| 连续复制，B=512 | 一条 v4 数据 load | 0 |
| 逐元素间接，B=512 | 一条 v4 索引 load，四条标量数据 load | 0 |
| 整行间接，D=512 | 标量行号 load，一条 v4 数据 load | 0 |
| 整行间接，D=37 | 标量行号 load，标量数据 load | 0 |

表里统计的是编译产物中的静态指令。请求数、sector 和耗时还取决于执行网格与索引分布，测量方法见[访存跨层分析](../analysis/coalescing.md#_7-从布局选择追到硬件请求与执行时间)。

## 5. `tl.gather` 怎样选择线程间通信

### 5.1 输入已经是块值

另一种代码先读取一个值块，再从块内选择：

```python
d = tl.arange(0, B)
x = tl.load(X + d)
index = tl.load(Index + d)
y = tl.gather(x, index, axis=0)
tl.store(Y + d, y)
```

当 B=128，真实 TTIR 包含：

```mlir
%y = tt.gather %x_1[%index_3] {axis = 0 : i32}
    : (tensor<128xf32>, tensor<128xi32>) -> tensor<128xf32>
```

块中的值分布在线程局部寄存器里。输出所需的值可能属于其他 lane，也可能在另一个 warp。Gather lowering 必须根据布局把它送到消费者。

### 5.2 布局证明通信范围

`GatherLoweringHelper::isWarpLocal` 将源和索引布局转为 Linear Layout，检查沿 gather 轴变化时是否会改变 warp/CTA 归属，以及其余维度的拥有者是否匹配。满足这些条件时，某个输出所能选择的源值都在同一 warp；实现还检查 lane 对其余维度的映射，以适配当前代码生成路线。[判断源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1096)

实际转换按这个结果分支：

```cpp
if (helper.isWarpLocal()) {
  emitWarpLocalGather(op, adaptor, rewriter);
} else {
  emitGatherInShared(op, adaptor, rewriter);
}
```

Warp 内可以用 shuffle 按索引读取其他 lane 的寄存器值；跨 warp 则将源块写入 shared，等待写入完成，再按动态索引读回。[Gather lowering](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/GatherOpToLLVM.cpp#L35)

本次相同写法的两种块大小得到：

| 输入块 | PTX 中的块内搬运 | Ada SASS | shared |
|---|---|---|---:|
| 32 个 f32 | `shfl.sync.idx.b32` | `SHFL.IDX` | 0 B |
| 128 个 f32 | `st.shared` → `bar.sync` → `ld.shared` | `STS` → `BAR.SYNC.DEFER_BLOCKING` → `LDS` | 512 B |

B=128 的源值分布在四个 warp，任意索引允许跨 warp 选择。512B 恰好保存完整源块。改变布局、gather 轴或索引范围时，应重新检查通信范围，而不是只按元素数选择指令。

## 6. 观察与局部修改

[实验入口](../../../../../examples/triton/irregular/observe_indirect.py)保存六种 kernel 的 TTIR、完整 TTGIR、PTX、SASS，以及独立 Coalesce 的前后 IR。[报告](../../../../../examples/triton/results/irregular/indirect/report.json)还核对了十组数值路径，包括重复索引与 N=519 的输出尾部哨兵。

逐元素间接 kernel 分别输入连续、随机、步长 8 和全重复的索引，四次使用相同 PTX。运行时索引没有成为 JIT 特化参数。所有访问都满足输入约定：有效输出对应的索引落在合法输入范围；`i<N` 管理输出尾部，索引值本身的合法性由调用方保证。

从 blog 根目录运行，`--triton-opt` 指向自己的原生工具：

```bash
python examples/triton/irregular/observe_indirect.py --triton-opt /path/to/triton-opt
```

1. 将 `rows` 的 D 改成 256、1024，分别观察每线程元素数与 load 宽度，解释 128 位指令上限怎样参与选择。
2. 保持 `indirect` 源码不变，只将输入索引改为连续。先预测编译产物是否变化，再用同一个 kernel 核对。若准备添加对齐或连续性 hint，写清调用方必须保证哪条性质。
3. 将 tile gather 的输入索引全部设为 0，讨论“本次实际需要的来源”与“编译器按接口允许的来源”分别是什么；再检查生成代码。

下一章把连续行与动态专家区间结合，构造[Grouped GEMM](./06_grouped_gemm.md)。
