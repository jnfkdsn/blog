---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 7
title: U2：Triton 代码生成与行归约
updated: 2026-11-28
---

# U2：Triton 代码生成与行归约

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

在 [Scheduler 的 Softmax 案例](./scheduler.md#归约结果何时可用)中，减法可以直接使用行最大值 `tmp5`。如果只保留求最大值这一步，输入仍然要逐行读全，但编译器有几种分工办法。有的让一个实例做完整行，有的让多个实例分担同一行。优化的目标是让 GPU 有足够多的独立工作，又能以合适的块宽读完每份数据。

```python
y = x.amax(dim=1)       # x 是连续的 float32 CUDA 张量，形状 [M, N]，y 的形状 [M]
```

**先决定一行由几个程序实例分担。** 假设 `M=4`，每行有 1,048,576 列。一行交给一个实例，整个 GPU 就只有 4 份独立工作。在本机的 split 实验中，Lowering 把每行切成 16 段，先求 64 个段最大值，再汇总成 4 个行最大值。这换来了更多并行工作，也多出一块保存部分结果的 buffer 和一次 kernel 启动。到融合前 IR 就能看到这项选择，因为交给 Scheduler 的计算已经分成两层。[源码中的拆分判断](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1477) · [拆分后的 IR](../../../../../../examples/pytorch-compiler/inductor/u2/results/split/ir_pre_fusion.txt)

**接着决定每个实例怎样读完分给它的列。** 对有 4096 行的输入，本章的两个默认案例各用一个实例处理一行。1000 列可以整行覆盖；8193 列的案例则每轮处理 2048 列，更新局部最大值，五轮后写出结果。整行覆盖省去循环，分轮处理限制了每轮需要同时容纳的数据量。要还原这层选择，看生成的 kernel 有没有沿列循环，再把实际启动配置里的块宽代入索引。[短行 kernel](../../../../../../examples/pytorch-compiler/inductor/u2/results/short/output_code.py) · [长行 kernel](../../../../../../examples/pytorch-compiler/inductor/u2/results/long/output_code.py) · [启动配置](../../../../../../examples/pytorch-compiler/inductor/u2/results/report.json)

要读懂 64 个段最大值怎样汇总成 4 个值，先跟住其中一个实例，看它读哪些地址、如何处理尾部，以及部分结果留在哪里。相同的读法也适用于独自处理整行的实例。

<a id="tile"></a>

## 一、程序实例怎样找到自己的行

Triton 用同一段 kernel 代码启动许多程序实例（program）。每个实例用 `tl.program_id(0)` 取得自己在网格第 0 维的编号。把实例编号记为 `p`。下面是行归约生成代码里两个下标的写法，变量名稍作简化：

```python
row = p * XBLOCK + tl.arange(0, XBLOCK)[:, None]   # [XBLOCK, 1]
col = offset + tl.arange(0, R0_BLOCK)[None, :]     # [1, R0_BLOCK]
address = row * N + col                             # [XBLOCK, R0_BLOCK]
```

`XBLOCK` 表示一个实例负责几行，`R0_BLOCK` 表示它一轮处理多少列，两个下标广播后就得到一块数据的地址。假设一行有 8 列，`XBLOCK=2`、`R0_BLOCK=4`。实例 1 负责第 2、3 行。第一轮 `offset=0` 时读元素偏移 `16…19` 和 `24…27`；第二轮 `offset=4` 时读 `20…23` 和 `28…31`。最后要写的是 `y[2]` 和 `y[3]`。同一实例两轮都在处理自己的两行。

这里画的是**数据块的形状**。在本章的 NVIDIA kernel 里，一个实例的工作由一个线程块协作完成。`num_warps` 决定分给它几个 warp，每个 warp 有 32 个线程。1024 列可以由同一批线程各处理多个元素。读 Triton 代码时可以先按上面两条下标还原数据块，再去研究线程如何分摊它。[Triton 官方的行内 Softmax 示例](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)

<a id="persistent"></a>

## 二、短行一次读完，尾部怎样参与最大值

输入有 4096 行、每行 1000 列。本机生成的 **persistent reduction** 把一行放进一个宽 1024 的块。`XBLOCK=1`，所以实例 7 读第 7 行，最终写一个 `y[7]`。以下摘自这次生成的 kernel，`x0` 是行号，`r0_1` 是 0 到 1023 的列号。[完整生成代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/short/output_code.py)

```python
tmp0 = tl.load(in_ptr0 + (r0_1 + 1000*x0), r0_mask, eviction_policy='evict_first', other=0.0)
tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
tmp3 = tl.where(r0_mask, tmp1, float("-inf"))
tmp4 = triton_helpers.max2(tmp3, 1)[:, None].to(tl.float32)
tl.store(out_ptr0 + (x0), tmp4, None)
```

列号 1000 到 1023 已经超出这一行。`r0_mask = r0_index < 1000` 先保护访存：只有前 1000 个位置读取输入，其余位置由 `other=0.0` 填充。这时还有一个计算问题。如果整行都是负数，一个填充的 0 就会赢过真正的最大值。因此 `tl.where` 把这 24 个位置改成负无穷，再沿列方向求最大值。**同一个 mask 在两处解决了两件事：哪些地址可以读，以及哪些数可以进入归约。** [Triton 的 tl.load 定义](https://triton-lang.org/main/python-api/generated/triton.language.load.html)

一次覆盖整行，省去了归约方向的循环，也方便同一实例把读到的值用于后续逐元素计算，正如上一章的 Softmax。行越长，一次要容纳的列和临时值也越多。为了给这个工作集设一个上限，编译器还有另一种写法。

<a id="looped"></a>

## 三、长行分轮读取，部分最大值怎样留下来

仍然是 4096 行，把行长从 1000 改为 8193。本机生成 **looped reduction**，每个实例负责一行，每轮 2048 列。前四轮读到列 8191，第五轮只有列 8192 有效。五轮都在同一个实例内执行，循环结束时才写一次输出。[完整生成代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/long/output_code.py)

有一个容易看漏的细节：代码在循环里保留的是**一组**部分最大值。把块宽缩小到 4，用一行八个数手推，就能对上生成代码里的每个变量：

| 步骤 | 本轮读入 | 逐位置比较后留下的四个数 |
|---|---|---|
| 初始化 | | `[-∞, -∞, -∞, -∞]` |
| 读列 0 到 3 | `[-8, -3, -7, -6]` | `[-8, -3, -7, -6]` |
| 读列 4 到 7 | `[-9, -4, -2, -5]` | `[-8, -3, -2, -5]` |
| 合并这四个数 | | 行最大值 `-2` |

位置 2（从 0 编号）先后见到了列 2 和列 6，留下 `max(-7, -2)`。其他位置同理。把每个位置留下的最大值再取一次最大，就覆盖了整行。翻回 8193 列的生成代码，`_tmp2` 就是这张表的最后一列，只是宽度变成了 2048。下面保留了循环的计算顺序，简化了下标命名：

```python
acc = tl.full([XBLOCK, R0_BLOCK], float("-inf"), tl.float32)
for offset in tl.range(0, 8193, R0_BLOCK):
    col = offset + tl.arange(0, R0_BLOCK)[None, :]
    valid = col < 8193
    v = tl.load(in_ptr0 + row * 8193 + col, valid, other=0.0)
    candidate = tl.maximum(acc, v, tl.PropagateNan.ALL)
    acc = tl.where(valid, candidate, acc)
row_max = triton_helpers.max2(acc, 1)[:, None]
tl.store(out_ptr0 + row, row_max, None)
```

最后一轮，位置 0 把列 8192 的值与历史最大值比较。其余 2047 个位置保留原来的 `acc`。末尾的 `max2` 合并这些历史结果。分轮读取让一行可以远长于块宽，代价是每一轮都要更新累积量，下一轮依赖这次更新。

### 块宽和循环分别由谁决定

这里有两个先后发生的选择。**先决定生成什么形状的程序，再给这个程序选启动配置。** 对本例，编译器把输出行数作为 `x` 范围、把归约列数作为 `r0` 范围。这样 `r0` 相邻的位置对应连续内存。SIMD 调度代码从输出和归约的迭代范围构造分块轴；对其他布局，还会考虑哪个方向的访问连续。[分块轴选择](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/simd.py#L4775)

随后，Triton 后端将 kernel 的归约特征交给 `should_use_persistent_reduction`。这两个案例在生成代码中都标为 `ReductionHint.INNER`。沿它们经过的普通分支看，允许 persistent 时，策略把归约长度与 1024 比较：1000 在界内，8193 超出。前者可以将覆盖整行的宽度 1024 写进程序；后者生成带 `R0_BLOCK` 参数的循环。其他归约布局以及 cooperative、multi-kernel 配置在同一函数中有各自的判断。[Triton 调用位置](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/triton.py#L3759) · [persistent 选择条件](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L442)

打开长行案例的 `output_code.py`，签名里只有 `R0_BLOCK: tl.constexpr`，循环步长的实值要到**启动配置**里找。生成代码上的 `@triton_heuristics.reduction` 根据规模提示、访问方式和设备形成候选；这些候选可以有不同的 `XBLOCK`、`R0_BLOCK` 和 `num_warps`。块越宽，读完一行所需的轮数越少，但每次需要处理更多值。遇到需要实测选择的多个候选，autotuner 会比较耗时并保留选中的 launcher。实验报告记录实际运行的 launcher 配置，因此可以把代码里的步长代回去。[配置入口](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/triton_heuristics.py#L4693) · [候选计时与选择](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/runtime/triton_heuristics.py#L1877) · [实测配置](../../../../../../examples/pytorch-compiler/inductor/u2/results/report.json)

用同一份 1000 列输入，只关闭 `triton.persistent_reductions`，就能把“生成了循环”和“循环实际走了几轮”分开看：

| 输入与设置 | 代码组织 | 每实例行数 | 每轮列数 | 每行轮数 | warps | 中位耗时 |
|---|---|---:|---:|---:|---:|---:|
| 4096 × 1000，默认 | 整行 | 1 | 1024 | 1 | 1 | 0.111 ms |
| 4096 × 1000，关闭 persistent | 循环 | 2 | 1024 | 1 | 8 | 0.098 ms |
| 4096 × 8193，默认 | 循环 | 1 | 2048 | 5 | 16 | 0.580 ms |

前两行做同一份工作，两份程序都只读一轮。关闭 persistent 后，每个实例负责的行数和协作的 warp 数也跟着变了；这次耗时差反映整份配置的效果。最后一行约有 8 倍的输入数据，适合拿来观察归约结构。测量来自 RTX 4060 Laptop GPU，程序预热后用 CUDA event 计时，按 U0 的清缓存口径取中位数。[关闭 persistent 的代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/short_loop/output_code.py) · [原始报告](../../../../../../examples/pytorch-compiler/inductor/u2/results/report.json)

<a id="split"></a>

## 四、行数太少时，多组实例怎样分担一行

如果输入只有 4 行，每行却有 1,048,576 列，上面的单实例循环即使每轮读 2048 列，每行仍要读 512 轮。更大的问题是，按一行一个实例划分，整个 GPU 总共只得到 4 份独立工作。本机有 24 个 SM，还有很多计算资源可以接手。

**Split reduction 把部分结果写成供下一次归约读取的张量。** 本例把每一行切为 16 段，先算 64 个段最大值，再算 4 个行最大值。最大值可以这样分组，因为整行最大的元素一定是它所在段的最大值。沿着第 2 行看：

1. 第一层中，实例编号 `32 + s` 负责第 2 行第 `s` 段，其中 `s = 0…15`。它从列 `65536*s` 开始读 65536 个数，把段最大值写到 `buf0[2, s]`。
2. 在同一 CUDA stream 上，第一层 kernel 完成后，第二层 kernel 才开始使用这些结果。负责第 2 行的实例读 `buf0[2, 0:16]`，取最大值写到 `y[2]`。

这次变化早于 Triton 代码生成。`Reduction.num_splits` 根据输出元素数、归约长度、布局以及设备条件决定拆分；拆分路径先构造段归约，物化中间张量，再用它的 loader 构造第二层归约。这正好接上 U1 的物化：这次需要保存的值是另一批实例将要读取的段最大值。进入 Scheduler 时，融合前 IR 里已经有两个节点。打开第一份产物找 `op0.sizes = ([4, 16], [65536])`，可以读出“有 4 × 16 个结果，每个结果归约 65536 个数”。到 wrapper 再找 `empty_strided_cuda((4, 16), ...)` 和前后两次 `.run(...)`，就能看到这块中间存储由谁写、由谁读。[拆分判断](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1477) · [构造两层归约](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L2220) · [融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u2/results/split/ir_pre_fusion.txt) · [两层生成代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/split/output_code.py)

这里也能区分两种“分块”：**looped** 把多轮工作交给同一个实例，部分最大值留在它的局部累积量里；**split** 把不同段交给不同实例，需要在实例间交接结果。两者可以同时发生。本例第一层就在每段内循环 32 轮（65536 ÷ 2048），第二层才一次覆盖 16 个段最大值。

同形状比较时，两组都关闭 cooperative reduction，以单独观察 `split_reductions`。允许拆分得到两个 kernel，中间张量占 256 字节，本次中位耗时 0.102 ms；关闭拆分后得到一个 kernel，耗时 0.109 ms。拆分增加一次启动和部分结果的读写，同时把第一层可并行的工作从 4 份增加到 64 份。这里的 16 段来自当前设备和输入的启发式选择。[关闭拆分的代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/unsplit/output_code.py)

<a id="exercise"></a>

## 五、练习：读出一份新 kernel 的分工

输入换成 `2048 × 3001`，仍然按行求最大值。打开 [exercise 的生成代码](../../../../../../examples/pytorch-compiler/inductor/u2/results/exercise/output_code.py)，找到 `def triton_red_fused_amax_0`，从[报告](../../../../../../examples/pytorch-compiler/inductor/u2/results/report.json)取 `exercise` 的实际配置。在纸上给实例 3 标出以下三件事：

1. 它负责哪一行？最后一轮从哪一列开始，有多少列有效？
2. 两轮读取中，累积量的位置 0 分别收到哪两列？位置 1500 在最后一轮怎样保留上一轮的值？
3. 假设整行都是负数，保留 `tl.load(..., other=0.0)`，把循环里的 `tl.where(..., tmp3, _tmp2)` 改为直接赋值 `_tmp2 = tmp3`。这一行最后会写出什么？是哪一步把这个值带进了结果？

<details>
<summary>完成标注后核对</summary>

配置是 `XBLOCK=1, R0_BLOCK=2048`。实例 3 负责第 3 行。第二轮覆盖列 2048 到 3000，共 953 个有效位置。位置 0 比较列 0 和 2048。位置 1500 的第二个列号是 3548，mask 为假，原代码选择旧的累积值。若直接赋值，越界位置会拿填充值 0 与已有负数取最大，末尾的行归约就会错误地选出 0。

</details>

要在自己的 GPU 上核对，从 blog 根目录、在实验的 GPU Python 环境里运行：

```bash
python examples/pytorch-compiler/inductor/u2/observe.py exercise
```

脚本用全负数构造输入，在偶数行最后一列放入唯一最大值，然后与 eager 逐行比较，并打印实际配置与生成代码路径。再将[脚本](../../../../../../examples/pytorch-compiler/inductor/u2/observe.py)中 `exercise` 的列数改为 4096，先预测最后一轮的有效列，再检查新产物中的步长和 mask。配置与真实形状一起决定有效范围。自己的输出保存在 `u2/runs/`，六组随文对照可以从[实验与参考结果](../reference_results.md#u2-results)打开。
