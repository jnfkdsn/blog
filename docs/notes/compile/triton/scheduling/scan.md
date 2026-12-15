---
order: 20
title: 并行扫描与有序前缀
---

# 并行扫描与有序前缀

扫描（scan）为每个位置计算一个前缀。例如输入 `[2,3,5,7]` 的包含式前缀和是 `[2,5,10,17]`：输出位置 `i` 保存从开头到 `i` 的和。压缩有效元素时，可以扫描每个位置的有效标志，为它分配输出位置；构建稀疏数据的偏移表时，也会扫描各行的元素数量。

编译器需要把这条有顺序的依赖拆成并行工作。核心方法是：**先在局部片段内扫描，再求出进入各片段的前缀，最后把前缀补到片段结果上。** 线程内、warp 内和跨 warp 都能复用这种分层思路。与归约相比，扫描还要保留每个位置的结果，以及“前面的片段先合并”这一顺序。

## 1. 扫描需要保留什么

### 1.1 包含式、排除式与反向扫描

对加法而言，几种输出关系如下：

| 输入 `[2,3,5,7]` | 输出 | 位置 `i` 的含义 |
|---|---|---|
| 正向包含式 | `[2,5,10,17]` | `x[0] + … + x[i]` |
| 正向排除式 | `[0,2,5,10]` | `x[0] + … + x[i-1]` |
| 反向包含式 | `[17,15,12,7]` | 从右端扫描到 `x[i]` |

Triton 的 `associative_scan` 产生包含式结果，`reverse=True` 选择反向。排除式加法前缀可以由包含式结果右移一位、首位补 0 得到。归约只留下最终的 17；扫描需要保留四个位置各自的部分结果。

### 1.2 结合性让片段可以并行

设合并操作为 `⊗`。如果它满足结合性，前缀可以写成：

$$
(x_0\otimes x_1)\otimes(x_2\otimes x_3).
$$

两个括号中的片段可以先独立计算，再合并结果。片段之间的先后顺序仍然保留：左侧片段在逻辑序列中更早。结合性允许改变括号，交换性才允许交换左右操作数；扫描可以处理满足结合性但不满足交换性的操作。

这也是合并 region 的职责：定义“较早部分的状态”和“较晚部分的状态”怎样接成一个状态。浮点加法的重结合会产生舍入差异，需结合[归约数值语义](../semantics/reduction_numerics.md)验收；下面使用范围受控的整数，让顺序和数据流更容易观察。

### 1.3 并行轮数与总工作量的取舍

将 n 个值分给 n 个参与者，可以按两种经典结构求前缀。Hillis–Steele 让每个位置依次合并距离 1、2、4……的前驱结果，每轮把已覆盖的前缀长度翻倍。Blelloch 则先沿树向上合并片段总和，再向下传递进入各片段的前缀。

| 结构 | 并行深度 | 合并操作总量 | 主要取舍 |
|---|---|---|---|
| Hillis–Steele 倍增 | `log₂(n)` 轮 | `O(n log n)` | 轮数较少，各位置重复参与较多合并 |
| Blelloch 上扫、下扫 | 两趟各 `log₂(n)` 轮 | `O(n)` | 减少总工作，增加传播阶段及中间状态交接 |

这里假设 n 为 2 的幂，合并操作成本固定。标准 Blelloch 直接得到排除式前缀，转为包含式结果还需接上当前位置的值。在一个 32-lane warp 内，倍增只需五轮，shuffle 可以直接交换寄存器，因而这种结构很适合用作小范围组件；处理大数组时，总工作量与跨线程通信更重要，可以组合局部扫描、片段总和扫描与 carry 回填。具体同步成本取决于交换发生在寄存器、warp 还是 shared 层，不能仅按算法轮数计算 CTA 屏障数。[GPU Gems 的两种扫描算法](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)

下面的 Triton lowering 就采用分层组合：线程内顺序扫描连续元素，warp 内对片段总和作倍增，再处理跨 warp 的 carry。它把便宜的小范围通信与较少的跨 warp 交接结合起来。

## 2. 一个线程处理连续两个元素

先看八个元素 `[1,2,3,4,5,6,7,8]` 分给四个线程，每线程持有相邻两个值：

| 线程 | 输入 | 本地包含式前缀 | 片段总和 | 进入片段的 carry | 最终前缀 |
|---:|---|---|---:|---:|---|
| 0 | `[1,2]` | `[1,3]` | 3 | 0 | `[1,3]` |
| 1 | `[3,4]` | `[3,7]` | 7 | 3 | `[6,10]` |
| 2 | `[5,6]` | `[5,11]` | 11 | 10 | `[15,21]` |
| 3 | `[7,8]` | `[7,15]` | 15 | 21 | `[28,36]` |

`carry` 是进入当前片段之前，所有早期元素的合并结果。线程 2 的 carry 是 `1+2+3+4=10`，把它加到本地 `[5,11]` 后就得到 `[15,21]`。

求 carry 只需要各片段的总和 `[3,7,11,15]`。对这四个数做包含式扫描，得到 `[3,10,21,36]`；再取前一片段的结果，就得到 carry `[0,3,10,21]`。因此线程间传送片段总和即可，所有本地前缀都可以留在本线程。

[真实 kernel](../../../../../examples/triton/scan/observe.py)将这个结构扩展到 256 个元素、四个 warp：

```python
@gluon.jit
def add(a, b):
    return a + b

@gluon.jit
def prefix(x, out, n, L: gl.constexpr, B: gl.constexpr,
           REVERSE: gl.constexpr):
    i = gl.arange(0, B, layout=L)
    v = gl.load(x + i, i < n, other=0)
    s = gl.associative_scan(v, 0, add, reverse=REVERSE)
    gl.store(out + i, s, i < n)
```

取 `B=256`、`BlockedLayout([2],[32],[4],[0])`、`REVERSE=False`，线程编号 `t` 持有位置 `2*t` 和 `2*t+1`。[TTGIR](../../../../../examples/triton/results/scan/contiguous2/input.mlir)记录完整的扫描结果类型：

```mlir
%6 = "tt.scan"(%5) <{axis = 0 : i32, reverse = false}> ({
^bb0(%arg3: i32, %arg4: i32):
  %9 = arith.addi %arg3, %arg4 : i32
  tt.scan.return %9 : i32
}) : (tensor<256xi32, #blocked>) -> tensor<256xi32, #blocked>
```

输入和输出都保留 256 个元素及原布局。lowering 要为这 256 个输出构造前缀，region 中的加法会在不同层次被重复应用。

## 3. Warp 扫描与 carry 回填

### 3.1 先扫描连续片段

[ScanOpToLLVM.cpp 的 `scanThreadContiguousElements`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp#L28)按扫描轴上的连续片段分组，逐个累积线程持有的值。对于当前布局，每个线程有一个长度为 2 的片段，得到 `[v0, v0+v1]`。

接下来的 `warpScan` 只选择连续片段的最后一个值：

```cpp
unsigned elementIdx = (srcIndex / elementStride) % scanElementsPerThreads;
// Only consider the last element of each contiguous chunk of elements.
if (elementIdx != scanElementsPerThreads - 1)
  continue;
```

这份值是整个片段的总和。它携带了计算其他线程 carry 所需的全部信息，较早的本地前缀继续留在原寄存器槽中。

### 3.2 Shuffle-up 保留前缀方向

warp 中各 lane 的片段总和使用距离 `1、2、4、8、16` 的 shuffle-up 合并。仍用四线程总和 `[3,7,11,15]` 展示每轮结果：

```text
初始             [3,  7, 11, 15]
向前取距离1      [3, 10, 18, 26]
向前取距离2      [3, 10, 21, 36]
```

第二轮中，lane 2 将 lane 0 的 3 放到自己已有的 `7+11` 前面。源码的关键调用是：

```cpp
shfl[j] = targetInfo.shuffleUp(rewriter, loc, acc[j], i * threadStride);
```

取得更早的片段后，以 `shfl` 为左操作数、`acc` 为右操作数：

```cpp
Value mask = b.icmp_sge(laneIdAxis, b.i32_val(i));
SmallVector<Value> tempAcc =
    accumulate(helper, rewriter, shfl, acc, mask);
```

`laneIdAxis >= i` 保证该位置有前驱；没有前驱的 lane 保留原值。`threadStride` 将扫描轴上的一步换成物理 lane 距离，例如二维布局中的同行位置可能隔着多个 lane。

对于当前一维连续布局，真实 [PTX](../../../../../examples/triton/results/scan/contiguous2/kernel.ptx)包含五个距离的 `shfl.sync.up.b32`，随后还有一次距离 1 的 shuffle-up，用来取得前一线程已经完成的片段前缀。这个 carry 再补到当前线程较早的本地元素上。

### 3.3 第一元素为什么需要单独选择

每个 warp 的第一个 lane 没有本 warp 内的前驱；整个序列的第一个线程也没有任何早期输入。这些位置要保留本地结果，或者接收前面 warp 的 carry。

源码通过 lane/warp 的位置条件选择正确输入。通用扫描的合并 region 未必提供显式单位元，因此实现通过“前驱存在时合并，否则保留当前值”处理边界。加法实验用 0 填充无效输入，但这与通用 lowering 怎样处理不存在的前驱是两项工作。

## 4. 跨 warp 前缀与 Shared 暂存

### 4.1 每个 warp 先交出一个总和

`sizePerThread=2` 时，每个 warp 处理连续 64 个元素。四个 warp 的内部扫描互相独立：warp 1 的第一个输出还缺 warp 0 的总和，warp 2 缺 warp 0、1 的总和。

若输入是整数 `1..256`，四个 warp 的数据关系为：

| warp | 输入范围 | 本 warp 总和 | 进入本 warp 的 carry |
|---:|---|---:|---:|
| 0 | 1..64 | 2080 | 0 |
| 1 | 65..128 | 6176 | 2080 |
| 2 | 129..192 | 10272 | 8256 |
| 3 | 193..256 | 14368 | 18528 |

例如 warp 2 的第一个输出是 `8256+129=8385`。它需要之前两块的总和，后面的 warp 总和则与它无关。

### 4.2 实现怎样限定早期 warp

`emitFastScan` 根据沿扫描轴持有独立数据的 warp 数选择路径。大于 1 时，它依次调用：

```text
storeWarpAccumulator → shared barrier → AddPartialReduce
```

`storeWarpAccumulator` 由每个 warp 最后一个有效 lane 保存片段总和；`AddPartialReduce` 读取这些总和，按 warp 编号累积，并为当前 warp 选择只包含早期 warp 的前缀。

源码中读取编号 `i` 的部分和后，用下列条件控制 carry 的推进：

```cpp
Value mask = b.icmp_sge(warpId, b.i32_val(i + 1));
accumulator.acc =
    accumulate(helper, rewriter, accumulator.acc, partialReduce);
```

`accumulator.acc` 逐步积累已读到的总和，随后更新的 `maskedAcc` 只接收当前 warp 之前的部分。比如当前 `warpId=2`，它接收到 warp 1 为止的前缀，保留 `2080+6176=8256`。

实际编译结果把四个整数总和存入 **16 字节 shared**。PTX 使用一次 `bar.sync 0`，之后读回四个总和，再选择正确的 carry。这些值补到本 warp 的片段前缀上，最后把前一线程的完整前缀传给本线程较早的寄存器槽。

同样每线程两个元素，改成单 warp、64 元素，所有有效数据已经位于一个 warp 内。lowering 使用 `AddPartialReduceOneWarp`，只靠寄存器交换完成 carry 回填，shared 和 CTA barrier 都变成 0。

## 5. 寄存器槽连续与逻辑元素连续

把 `sizePerThread` 从 2 改为 1，仍处理 256 个元素、四个 warp。线程 `t` 的两个寄存器槽现在对应：

```text
第一个槽：x[t]
第二个槽：x[t+128]
```

这两个位置之间隔着其他线程的 127 个输入。先把它们相加，无法得到任何一个位置所需的连续前缀。

源码按布局中的连续性拆分 chunk：`getAxisNumElementsPerThread()` 从 `getContigPerThread()` 取得连续片段长度。新布局的每个 chunk 长度为 1；一轮 CTA 覆盖 128 个位置，因此共需处理两轮逻辑区段。

```text
区段0：位置0..127
  分别扫描四个warp，每个warp得到一份总和

区段1：位置128..255
  分别扫描四个warp，再加上区段0的完整总和和本区段早期warp的总和
```

`AddPartialReduce` 在进入下一个 chunk 时继续保存已经累计的总前缀。实际暂存变为 `2个区段×4个warp×4字节=32字节`，PTX 中出现两组五轮 shuffle-up；序列中的连接仍由 carry 完成。

因此 `scanThreadContiguousElements` 按逻辑连续性选择片段，`warpScan` 扫描片段总和，后续阶段连接 warp 和区段。布局改变时，这三个阶段共同保持每个输出的前缀关系。

## 6. 非交换合并与分段扫描

### 6.1 用仿射函数检查操作数顺序

只检查整数加法，很难发现左右操作数被交换。考虑每个输入表示函数 `f(x)=a*x+b`，序列按先左后右执行。两段状态的合并应为：

$$
(a_L,b_L)\otimes(a_R,b_R)
=(a_Ra_L,\ a_Rb_L+b_R).
$$

结果表示先执行左侧函数、再执行右侧函数。函数组合满足结合性，但通常不满足交换性。例如：

```text
f0(x) = 2*x + 1
f1(x) = 3*x + 4
先f0后f1：6*x + 7
先f1后f0：6*x + 9
```

配套 `affine` kernel 用二元状态进行扫描。其[真实 region](../../../../../examples/triton/results/scan/affine/input.mlir)是：

```mlir
%9:2 = "tt.scan"(%5, %8) <{axis = 0 : i32, reverse = false}> ({
^bb0(%arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32):
  %14 = arith.muli %arg7, %arg5 : i32
  %15 = arith.muli %arg7, %arg6 : i32
  %16 = arith.addi %15, %arg8 : i32
  tt.scan.return %14, %16 : i32, i32
}) : (tensor<256xi32, #blocked>, tensor<256xi32, #blocked>) -> (tensor<256xi32, #blocked>, tensor<256xi32, #blocked>)
```

前两个 region 参数是较早片段的 `(a,b)`，后两个属于较晚片段。warp 交换时，两份分量都要传送；shared 暂存也由 16 字节增为 32 字节。实测第二个输出状态为 `(6,7)`，后续所有前缀与主机逐项函数组合一致。

### 6.2 在状态中携带段起点

分段扫描遇到新段时重置前缀。例如：

```text
值：      [2,3,5,7,11]
段起点：  [1,0,1,0, 0]
输出：    [2,5,5,12,23]
```

状态 `(value, head)` 同时携带局部结果与片段中是否出现过新段。合并左右片段时：

```python
@gluon.jit
def segmented_combine(v_left, h_left, v_right, h_right):
    return gl.where(h_right, v_right, v_left + v_right), h_left | h_right
```

右片段含新段时，右片段最后一段的结果与左片段无关；否则把左片段的结果接到右片段前面。`head` 的或运算把“整个片段是否含新段”继续向后传递，所以这项规则也能分层组合。

实验将段起点放在 0、7、63、64、129，覆盖线程内、warp 末端、warp 开头和后一 warp 内部。结果与顺序参考一致。生成的 shared 为 20 字节：四份 `i32` 值加四份以字节保存的标志。

## 7. 反向与跨 program 扫描

反向扫描沿逻辑轴从右往左建立前缀。固定版本的 `emitFastScan` 复用正向路径：先翻转寄存器 chunk、lane 数据和 warp 轴编号，执行正向扫描，再恢复输出位置。`reverse2` 的 PTX 因此包含用于翻转的 butterfly shuffle，同时仍保留正向 scan 的 shuffle-up。

多个 program 处理长序列时，各 program 缺少之前 program 的 carry。一个直接算法分为三步：

1. 各 program 独立扫描自己的块，同时保存块总和。
2. 扫描块总和，得到每块之前的 carry。
3. 将 carry 合并到各块的本地前缀。

这增加了全局临时存储和 kernel 启动，但显式建立了跨块顺序。`tt.scan` 负责一个 program 内块值的扫描；跨 program 的协作由更外层算法安排。

## 8. 产物对照与练习

[参考报告](../../../../../examples/triton/results/scan/report.json)记录六种配置在 RTX 4060 Laptop 上的数值检查：

| 配置 | 本地组织 | shared | 主要通信 |
|---|---|---:|---|
| `contiguous2` | 每线程连续两个值，256元素 | 16 B | 一组warp扫描、跨warp carry、本地回填 |
| `striped1` | 每线程两个相隔128的位置 | 32 B | 两个区段的warp扫描及区段连接 |
| `one_warp` | 单warp、64元素 | 0 B | warp扫描与本地回填 |
| `reverse2` | 连续两元素、反向 | 16 B | 翻转、正向扫描、恢复位置 |
| `affine` | 每位置两个i32状态分量 | 32 B | 两份状态一起交换 |
| `segmented` | i32结果与段标志 | 20 B | 根据右片段标志选择 carry |

测试覆盖空输入、单元素、尾部以及 warp 边界前后，输出后保留 16 个保护元素。[实验 README](../../../../../examples/triton/scan/README.md)集中说明编译和运行方式。

1. 比较 `contiguous2/input.mlir` 与 `striped1/input.mlir` 的布局。为线程 0、1 写出各自持有的两个逻辑位置，再说明 `striped1` 第二个槽需要的 carry 来自哪些位置。核对两份产物的 shared 大小。
2. 删除 `segmented` 输入的段起点 63，保留 64。先预测位置 63 和 64 的前缀受什么影响，再运行 `observe.py --check --case segmented --heads 0 7 64 129 --out runs/scan-heads`，与主机参考比较。

这里使用 Triton 3.8.0 的 Blocked 扫描路径；固定版本的 `ScanLoweringHelper::isSupported` 检查该编码。六种 kernel 均有原生 LLVM/PTX 和设备数值证据，跨 program 三步方案为算法说明，当前未做性能测量。
