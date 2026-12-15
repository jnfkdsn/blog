---
order: 10
title: Softmax：从块表达式到并行归约
---

# Softmax：从块表达式到并行归约

Softmax 的每个输出都依赖整行输入：先取得行最大值，再取得指数和，最后才能归一化。把这三段计算放进一个 GPU program，关键在于**中间结果怎样留在片上，以及整行统计量怎样交到各线程手中**。

前面的章节分别解释了归约、布局、共享内存和数学函数。现在把它们接成一条完整计算：程序作者决定一行由一个 program 处理，Triton 将块表达式分给线程，再把两次归约展开成局部计算和线程通信。与之对照，将相同算法分成三个 kernel，中间统计量和指数数组通过全局内存交接。

## 1. 算法依赖与 program 边界

### 1.1 两次归约决定数据何时可用

对一行有限的 FP32 输入，稳定的 Softmax 写为：

$$
m=\max_j x_j,\qquad e_j=\exp(x_j-m),\qquad
s=\sum_j e_j,\qquad y_j=e_j/s.
$$

减去最大值后，指数参数不大于零，并且至少一个有效位置的指数等于 1。它同时避免正向指数溢出，并为非空行提供正的分母。

这里有两段必须等待的依赖：线程取得整行的 `m` 后才能计算自己的 `e`；取得整行的 `s` 后才能将 `e` 变成最终输出。若希望输入只读一次，加载的 `x` 必须保留到第一次归约结束，指数 `e` 必须保留到第二次归约结束。

```mermaid
flowchart LR
  X[各线程持有自己的 x] --> M[线程协作求行最大值 m]
  X --> E[各线程计算 e = exp x-m]
  M --> E
  E --> S[线程协作求行指数和 s]
  E --> Y[各线程计算并写出 e/s]
  S --> Y
```

箭头表示值依赖。图中的整行统计量需要通信；逐元素的 `x`、`e`、`y` 可以沿同一线程的局部值接续。

### 1.2 合并计算与分段计算

配套程序采用两种执行组织：

| 组织 | kernel 工作 | 跨 kernel 的中间数组 |
|---|---|---|
| 单 kernel | 读取 → 最大值 → 指数 → 求和 → 输出 | 无 |
| 三 kernel | 求最大值；计算指数并求和；归一化 | 行最大值 `maxima`、指数数组 `exponentials`、行分母 `sums` |

单 kernel 省去全局中间数组和两次启动，代价是需要同时保留更多局部值。三 kernel 将计算拆开，各段完成后释放自己的线程状态，但下一段需要重新读取输入或中间数组。

这两种 program 边界由程序明确给出。Triton 编译每个 kernel 内部的块计算；三个独立启动之间的数据交接已经由宿主调用和全局数组确定。

## 2. 变长行与填充值

### 2.1 输入和输出契约

矩阵按连续行主序存储，形状为 `M×N`，`N>0`。每行还有有效长度 `lengths[row]`，满足 `0≤length≤N`：前 `length` 项参加 Softmax，其他输出写零。空行的全部输出也约定为零。

块宽 `B` 取不小于 `N` 的二次幂。单 kernel 分支的计算体如下，`x/out/lengths` 是设备指针，`N/B` 是编译期参数：

```python
row = tl.program_id(0)
j = tl.arange(0, B)
length = tl.load(lengths + row)
v = tl.load(x + row * N + j, j < length, other=-float('inf'))
maximum = tl.max(v, 0)
maximum = tl.where(length > 0, maximum, 0.0)
e = tl.exp(v - maximum)
total = tl.sum(e, 0)
denominator = tl.where(length > 0, total, 1.0)
tl.store(out + row * N + j, e / denominator, j < N)
```

`j<length` 控制输入参与计算；`j<N` 控制输出存储。这两个条件承担不同工作：长度以外但矩阵范围以内的位置仍要被写成零。

### 2.2 用数值检查边界处理

对于有效行 `[1,2,3]`、`B=4`：

| 步骤 | 块中的值 |
|---|---|
| masked load | `[1,2,3,-inf]` |
| 减去最大值 3 | `[-2,-1,0,-inf]` |
| 指数 | 约 `[0.135335,0.367879,1,0]` |
| 指数和 | 约 `1.503214` |
| 归一化 | 约 `[0.090031,0.244728,0.665241,0]` |

无效输入的 `-inf` 在 max 中不起作用，指数后成为零，在 sum 中也不起作用。

空行则需要额外处理：原始最大值为 `-inf`，直接做 `-inf-(-inf)` 会产生 NaN。代码将空行的 `maximum` 选成 0，此时所有指数为零；再把分母选成 1，最终得到约定的全零输出。这两条选择直接实现了空行语义。

## 3. 从块表达式到真实 TTGIR

### 3.1 归约 region 保留合并运算

固定 `N=1000、B=1024、num_warps=4`，[实际 TTGIR](../../../../../examples/triton/results/softmax/warps4_stage0/input.mlir)采用：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
```

`%10` 是 masked load 得到的 1024 个 FP32 值。第一次归约保留 max 的计算体：

```mlir
%11 = "tt.reduce"(%10) <{axis = 0 : i32}> ({
^bb0(%arg6: f32, %arg7: f32):
  %25 = arith.maxnumf %arg6, %arg7 : f32
  tt.reduce.return %25 : f32
}) : (tensor<1024xf32, #blocked>) -> f32
```

`%13` 是处理空行后的最大值。接下来的 splat、减法、指数及第二次归约仍直接对应算法：

```mlir
%14 = tt.splat %13 : f32 -> tensor<1024xf32, #blocked>
%15 = arith.subf %10, %14 : tensor<1024xf32, #blocked>
%16 = math.exp %15 : tensor<1024xf32, #blocked>
%17 = "tt.reduce"(%16) <{axis = 0 : i32}> ({
^bb0(%arg6: f32, %arg7: f32):
  %25 = arith.addf %arg6, %arg7 : f32
  tt.reduce.return %25 : f32
}) : (tensor<1024xf32, #blocked>) -> f32
```

`%16` 同时供给求和和最终除法。它在 IR 中是 SSA 值，最终是否需要额外存储，取决于 lowering 和目标寄存器分配。

### 3.2 布局决定每个线程负责哪些位置

这组一维布局的坐标关系为：

$$
j=lane+32\,warp+128\,slot,\quad slot=0,\ldots,7.
$$

例如 warp 1、lane 3 持有 `j=35,163,291,419,547,675,803,931`。每线程有 8 个输入，warp 内相邻 lane 对应相邻列。

第一次归约先合并这 8 个局部值，再用 shuffle 合并同 warp 的 32 个局部最大值，得到 4 个 warp 最大值。跨 warp 交换后形成整行最大值，并交给需要计算指数的线程。第二次归约采用同样的通信组织，只将合并运算换成加法。

[ReduceOpToLLVM](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp#L54)先执行：

```cpp
std::tie(regLl, accs) =
    reduceWithinThreads(op, std::move(regLl), std::move(accs), rewriter);

// Then reduce across threads within a warp.
std::tie(regLl, accs) =
    reduceWithinWarps(op, std::move(regLl), std::move(accs), rewriter);
```

`regLl` 描述当前局部结果的布局，`accs` 保存这些结果。接下来，归约轴仍分布在多个 warp 时，源码构造 `getInterLayout`，通过 `convertLayoutValues` 交换局部结果，再做一轮 warp 内合并。这就是“块归约”变成具体线程指令的连接点，详细的轴位选择见[归约实现](../scheduling/reduction.md)。

## 4. 局部值、共享暂存与三条屏障

### 4.1 两次归约复用 16 字节

四个 warp 的 FP32 局部结果只需要 `4×4=16` 字节。[分配后的 IR](../../../../../examples/triton/results/softmax/warps4_stage0/allocated.mlir)中，两条 `tt.reduce` 都获得 `allocation.offset=0`，模块的 `ttg.shared=16`。

第一次归约结束后，行最大值已经进入各线程局部值，先前的 shared 暂存可以用于第二次归约。但不同 warp 到达下一次写入的时间可能不同：快的 warp 要等其他 warp 读完旧暂存，才能覆盖它。

[Membar 分析](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Membar.cpp#L366)把下一次 scratch 写入与先前读写区间比较：

```cpp
curBlockInfo.syncWriteSlices[scratchSlice].insert(op);
auto insertCTABarrier =
    blockInfo->isIntersected(curBlockInfo, filter, allocation);
if (insertCTABarrier) {
  builder->setInsertionPoint(op);
  insertBarrier(op, builder);
}
```

因此实际 [PTX](../../../../../examples/triton/results/softmax/warps4_stage0/kernel.ptx)中有三条 `bar.sync`，分别保护：

| 顺序 | 屏障前后的操作 | 需要保证的关系 |
|---|---|---|
| 1 | 写 4 个局部最大值 → 读这些最大值 | 所有值写好后再读 |
| 2 | 读完最大值暂存 → 用同一空间写局部指数和 | 旧读取完成后再覆盖 |
| 3 | 写 4 个局部指数和 → 读这些指数和 | 所有值写好后再读 |

两次归约复用空间，额外同步保护复用过程；这正是[分配](../memory/allocation.md)和[同步](../analysis/synchronization.md)在完整算法中的合作。

### 4.2 指数数组沿线程局部值传递

warp 1、lane 3 的 8 个指数一直保留到第二次归约完成。实际 PTX 中，其中一个值由：

```ptx
ex2.approx.f32 	%r77, %r76;
```

产生，参与求和后，又直接用于：

```ptx
div.full.f32 	%r14, %r77, %r106;
```

`%r106` 是处理空行后的行分母。中间的 shared 写入保存的是 warp 部分和，完整指数数组由各线程自己的局部值保存。这次工具报告 `spills=0`，也没有为指数数组分配全局中间区。

`math.exp` 经 NVIDIA lowering 变成 `log2(e)` 乘法和近似 `ex2`；对应的误差与函数选择见[数学函数](../semantics/math_functions.md)。两个执行组织都采用相同的指数路径，便于比较存储与通信的变化。

## 5. 改变 warp 数与 kernel 边界

### 5.1 一个 warp 与四个 warp

保持 `B=1024`，改成一个 warp 后，坐标变成 `j=lane+32×slot`，每线程持有 32 个元素。归约在这个 warp 内完成，共享暂存和 CTA 屏障都消失；线程局部值的数量则增加。

本次 `sm_89` 编译产物的资源为：

| 合并版本 | 局部元素/线程 | shared/字节 | PTX 屏障数 | 实际寄存器/线程 | spills |
|---|---:|---:|---:|---:|---:|
| 1 warp | 32 | 0 | 0 | 72 | 0 |
| 4 warp | 8 | 16 | 3 | 26 | 0 |

局部元素数量可以从布局推导，寄存器数量则由目标工具链报告。寄存器还保存地址、谓词、局部归约结果等状态，所以不能直接用 8 或 32 代替工具报告。

增加 warp 数降低单线程负担，同时增加线程和通信资源。最终吞吐还受到每个 SM 可同时驻留的 program 数、行数以及访存影响，需要结合具体形状测量。

### 5.2 三个 kernel 增加了哪些数据交接

令所有行都有效，按 FP32 元素统计三个 kernel 的逻辑数组读写：

| kernel | 读取 | 写出 |
|---|---|---|
| max | `MN` 个输入 | `M` 个最大值 |
| exp + sum | `MN` 个输入、`M` 个最大值 | `MN` 个指数、`M` 个分母 |
| normalize | `MN` 个指数、`M` 个分母 | `MN` 个输出 |

合计 `5MN+4M` 个 FP32 元素；单 kernel 是 `2MN`。另有长度数组：合并版本逻辑读取 `M` 个 i32，分段版本读取 `2M` 个。

这些是算法层面的数组流量。缓存、内存事务和 scalar 广播会改变硬件实际搬运量。三 kernel 也增加两次启动，并让后续 kernel 等待前一个完成；耗时差异要结合这些成本解释。

## 6. 数值与设备结果

[数值报告](../../../../../examples/triton/results/softmax/report.json)覆盖列数 `1、17、128、257、1000`，每组有空行、满行、半行和尾部少一项。输入包括随机值、加上 1000 的随机值和常数行；分别运行 1/4 warp、合并/分段两个版本，共 60 组矩阵检查。与 FP64 稳定 Softmax 比较，最大绝对误差约为 `1.92e-8`；无效输出为零，输出尾部哨兵保持。

在 RTX 4060 Laptop、`512×1000` 满行输入上，预热后使用 CUDA event 计时，六轮交替反转测试顺序：

| 执行组织 | 六轮中位耗时/μs | 各轮范围/μs |
|---|---:|---:|
| 单 kernel，1 warp | 23.04 | 22.53–25.60 |
| 单 kernel，4 warp | 24.58 | 23.62–25.06 |
| 三 kernel，各 1 warp | 35.84 | 35.84–38.91 |
| 三 kernel，各 4 warp | 37.89 | 37.89–38.91 |

同为 4 warp，合并版本的时间约为分段版本的 65%。它同时减少中间数组交接和 kernel 启动。1 与 4 warp 的合并版本较接近，部分轮次的次序也变化；这次测量支持“分段交接有明显成本”，配置选择还需覆盖目标形状。

计时使用 `triton.testing.do_bench`，每次测量前由该工具清理缓存；事件区间包住一次完整调用序列。三个 kernel 的区间也包含它们之间的 GPU 等待和可能的主机提交间隙。表中数据是整次调用耗时，未分离测量 DRAM 流量或单条归约指令延迟。

## 7. 观察与局部任务

完整计算与分段分支见[observe.py](../../../../../examples/triton/softmax/observe.py)。从 blog 仓库根目录、已激活的 GPU 环境运行：

```bash
python examples/triton/softmax/observe.py --check --bench --out examples/triton/runs/softmax
```

每个 `warps*_stage*` 目录保存 TTIR、TTGIR、LLVM IR 和 PTX，报告保存正确性、资源和逐轮耗时。加入 `--triton-opt` 可保存原生分配和 lowering 结果，工具路径见[构建说明](../guides/source_build.md)。参考结果的目录与重新运行的 `runs` 分开，便于对照。

1. 将列数改为 33、warp 数改为 2：`--cols 33 --warps 2 --check`。先推导各线程持有的列和跨 warp 部分结果数，再核对 `shared_bytes`、屏障与数值。保持空行和尾部哨兵检查。
2. 在独立副本中将空行的 `maximum` 选择删除，保留其他代码。先推导空行的指数、分母和输出，再运行 `--check` 定位失败位置；恢复选择后，解释为什么输入 mask 与输出 mask 仍需分别保留。

这份实现面向一行能在一个 program 内完成的情况。更长行可以通过多轮读取或跨 program 统计降低局部状态；这会重新安排最大值、指数和与最终输出之间的交接。后面的[Attention](./attention.md)将进一步用在线统计量连接分块矩阵计算。

原生版本、命令和数据文件见[实验说明](../../../../../examples/triton/softmax/README.md)。[官方 Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)还给出了循环处理多行的 persistent 组织，可以与这里的一行一个 program 对照。
