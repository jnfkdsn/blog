---
order: 60
title: Program 调度、Persistent 与负载均衡
---

# Program 调度、Persistent 与负载均衡

前面的流水和寄存器优化解决一个 program 内部怎样计算。整张 GPU 上还要回答另一组问题：有多少任务，哪些任务交给同一个 program，哪些输入有机会在相邻任务间复用，以及最后是否只剩少量长任务。

**工作分配把算法任务映射到 program 实例。** 改变映射可以改善缓存局部性；让一个 program 连续处理多个任务可以复用执行状态；拆分长任务可以增加整卡并行度。这些收益分别伴随索引、驻留、通信和合并成本。本章先确定任务与实例的关系，再用同一个矩阵乘计算体比较三种选择。

## 1. 任务、Program 与设备执行

### 1.1 一个输出 tile 是一项任务

计算 `C[M,N]=A[M,K] @ B[K,N]`，输出按 BM×BN 分块，任务数量是：

$$
Q=\lceil M/BM\rceil\lceil N/BN\rceil.
$$

一项任务知道自己的输出坐标，遍历 K，并写回一个 tile。输入复用、累加、mask 和内部流水继续由块程序实现。

最直接的安排启动 Q 个 program，每个只完成一项任务。persistent 安排启动 P 个 program，让每个在内部遍历若干任务。split-K 则改变任务定义：一项任务只计算一个输出 tile 的部分 K，随后合并。

| 安排 | 任务的含义 | Program 数量 | 新增的工作 |
|---|---|---:|---|
| 每 tile 一个 program | 完整输出 tile | Q | tile 坐标计算 |
| Persistent | 完整输出 tile | P，常小于 Q | program 内的任务循环 |
| Split-K=S | 输出 tile 的一段 K | 通常 Q×S | 部分结果与合并 |

这里讨论的 NVIDIA 实验采用 `num_ctas=1`，每个 program 对应一个 CTA。设备根据资源和可用 SM 分派 CTA；program_id 是计算使用的编号。算法必须允许这些 CTA 以任意合法次序完成。

### 1.2 静态分配首先保证覆盖

若一个 program 完成多项任务，可以按 `task=pid+k*P` 遍历。Q=10、P=3 时：

| Program | 依次处理的任务 |
|---|---|
| 0 | 0、3、6、9 |
| 1 | 1、4、7 |
| 2 | 2、5、8 |

每个 `0≤task<Q` 都有唯一余数 `task%P`，所以任务恰好出现一次。覆盖正确之后，才进一步比较每项任务的成本和它们之间的数据关系。

## 2. Grouped Ordering：改变任务编号到坐标的映射

### 2.1 缓存复用来自共享的输入块

同一 M tile、不同行 N tile 的输出共享 A；同一 N tile、不同 M tile 的输出共享 B。若近期执行的任务需要相同输入，后续读取有机会命中缓存。

普通行优先次序先遍历一整行 N tile。Grouped ordering 把若干 M tile 组成一组，在组内先沿 M 方向走，再切换 N。它缩短同一 B tile 被不同 M tile 使用的间隔，同时限制需要保持的 A tile 集合。[官方矩阵乘教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)用同一思路解释 program 重排与 L2 复用。

设输出有 5 行 tile、3 列 tile，GROUP=4：

| 编号 | 行优先 `(m,n)` | Grouped `(m,n)` |
|---:|---|---|
| 0–3 | (0,0)、(0,1)、(0,2)、(1,0) | (0,0)、(1,0)、(2,0)、(3,0) |
| 4–7 | (1,1)、(1,2)、(2,0)、(2,1) | (0,1)、(1,1)、(2,1)、(3,1) |
| 8–11 | (2,2)、(3,0)、(3,1)、(3,2) | (0,2)、(1,2)、(2,2)、(3,2) |
| 12–14 | (4,0)、(4,1)、(4,2) | (4,0)、(4,1)、(4,2) |

这张表定义编号与坐标。设备上的实际同时驻留、缓存竞争和 CTA 完成次序仍会影响收益。

### 2.2 最后一组的高度参与除法和余数

[实验](../../../../../examples/triton/work_distribution/observe.py)中的完整坐标函数是：

```python
@triton.jit
def tile_coords(task, GM:tl.constexpr, GN:tl.constexpr, GROUP:tl.constexpr):
    group=task//(GROUP*GN)
    first=group*GROUP
    height=tl.minimum(GM-first,GROUP)
    inside=task%(GROUP*GN)
    return first+inside%height,inside//height
```

`GROUP*GN` 给出一个完整组的任务数；`first` 是该组首个 M tile。最后一组可能较矮，因此组内列优先映射使用实际 `height`。

上例任务 13 落入第二组，`first=4、height=1、inside=1`，得到 `(4,1)`。如果仍用 GROUP=4 作组内除数，会得到不存在的行 5，并漏掉真实任务。这是分组尾部必须纳入映射的原因。

固定版本的 [`03-matrix-multiplication.py`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/03-matrix-multiplication.py#L257)先计算实际组高，再用同样的组内余数得到坐标。实际 mapping kernel 把每项任务的 `(m,n,pid)` 写出，报告中可直接核对完整表。

## 3. Persistent：将任务循环放进 Program

### 3.1 编译器看到的是嵌套循环

实验的外层任务循环与内层 K 循环共享同一计算体：

```python
    for task in range(tl.program_id(0),gm*gn,tl.num_programs(0)):
        mi,ni=tile_coords(task,gm,gn,GROUP)
        m=mi*BM+tl.arange(0,BM)
        n=ni*BN+tl.arange(0,BN)
        acc=tl.full((BM,BN),0,tl.float32)
```

随后内层循环完成 dot，写出 tile。每项新任务将 acc 初始化为零。跨任务可以保留地址计算用的元数据、线程执行环境，并复用片上空间；上一 tile 的累加结果已经写回。

完整 kernel 同时用于普通和 persistent 对照。宿主启动 Q 个 program 时，每个外层循环只执行一次；启动 P<Q 个时，循环按实际网格宽度跨步。这里的任务分配由 kernel 算法和 launch grid 共同指定。

### 3.2 从实际 TTIR 看任务循环

对 `M=129、N=257、BM=32、BN=64`，共有 5×5=25 项任务。[实际 TTIR](../../../../../examples/triton/results/work_distribution/main_g4_p3_s1/ttir.mlir)包含：

```mlir
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    scf.for %arg3 = %1 to %c25_i32 step %2  : i32 {
```

`%arg3` 是任务编号，随后通过 grouped 映射得到输出坐标。内层 K 循环的初值是零累加器：

```mlir
      %22 = scf.for %arg4 = %19 to %21 step %c32_i32 iter_args(%arg5 = %cst_6) -> (tensor<32x64xf32>)  : i32 {
```

`%cst_6` 是 32×64 的 FP32 零张量。外层每次进入内层循环都从它开始。后续 TTGIR 给 dot 和缓冲添加布局，安排内部流水；任务编号仍决定读写哪块矩阵。

[官方 persistent 实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/09-persistent-matmul.py#L312)用 `NUM_SMS` 作为步长：

```python
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
```

其中 `flatten=True` 又为编译器提供嵌套循环合并请求。当前对照保留普通任务循环，便于单独观察 program 数的影响；更完整的 persistent GEMM 还可结合流水、TMA 与 warp 分工。

### 3.3 Program 数怎样影响吞吐

较少 program 可以减少 CTA 周转，方便在任务间保留状态；同时也减少可用的独立 warp。设备可以同时驻留多个 CTA 时，每 SM 只安排一个长驻 CTA 可能留下资源余量，并削弱延迟隐藏。

本机有 24 个 SM。对 512 项任务，P=24 时每个 program 完成 21 或 22 项；P=48 时为 10 或 11 项。P 的选择需要结合单 CTA 的资源、独立工作数量与设备执行效果。

实际测量使用相同的 `1024×1024×512` 输入、32×64 tile、4 warp、3 stage：

| 安排 | 总 CTA | 寄存器/线程 | shared/CTA | 六轮中位数 | 六轮范围 |
|---|---:|---:|---:|---:|---:|
| 行优先，每 tile 一个 program | 512 | 80 | 12 KiB | 72.64 μs | 69.26–76.13 |
| GROUP=4，每 tile 一个 program | 512 | 80 | 12 KiB | 70.86 μs | 66.12–76.25 |
| GROUP=4，P=24 | 24 | 80 | 12 KiB | 105.95 μs | 102.08–112.65 |
| GROUP=4，P=48 | 48 | 80 | 12 KiB | 76.11 μs | 72.89–80.58 |

P=24 明显更慢，P=48 缩小了差距。这个对照显示 program 数是实际需要选择的参数。前两行的差异落在各轮波动范围内，当前测量只支持较小差异；若要把它归因为缓存命中，需要再采集对应计数。

## 4. Split-K：增加任务，同时增加合并

### 4.1 从完整输出改为部分输出

若 M/N 小、K 很长，Q 可能很少。将 K 拆成 S 段，会使每项任务计算：

$$
P_{s,m,n}=\sum_{k\in K_s} A_{m,k}B_{k,n},\qquad C_{m,n}=\sum_s P_{s,m,n}.
$$

这增加可同时执行的任务，也缩短每项任务的依赖链。新的代价是部分结果写读、第二次启动和合并计算。

实验以第二个 program 维度选择 K 段，并将段长向 32 对齐：

```python
    part=tl.program_id(1)
    chunk:tl.constexpr=tl.cdiv(K,32*SPLIT)*32
```

段 s 遍历 `[s*chunk,(s+1)*chunk)`，加载用 `k<K` 保证尾部。即使最后几段完全位于有效 K 之外，它们也生成零部分结果。每段写独立的 `partials[s,m,n]`，随后同一 stream 中的 merge kernel 相加。

### 4.2 临时空间和计时范围

`M=N=64`、32×64 tile 时，完整输出只有两项任务。K=4096，S=4 将其变成 8 个 CTA；S=16 变成 32 个 CTA。

FP32 部分数组大小为 `S*M*N*4`。S=4 时为 64 KiB，先写这 64 KiB，再由合并读取，最后写 16 KiB 输出；S=16 时部分数组为 256 KiB。当前实现采用覆盖写，因此无需清零部分结果。

同一输入、六轮交替测量得到：

| Split-K | 第一阶段 CTA | 每段 K 长度 | 临时空间 | 完整计算中位数 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 4096 | 0 | 36.13 μs |
| 4 | 8 | 1024 | 64 KiB | 11.71 μs |
| 16 | 32 | 256 | 256 KiB | 6.57 μs |

表中 S>1 的时间包含部分 GEMM 和 merge 两个 kernel，分配位于计时外。在这个原本只有两个 CTA 的任务中，新增并行度抵消了合并成本。继续增加 S 会让有效 K 更短、临时空间更多，最终需要重新评估。

若改成原子累加到同一个输出，必须准备正确初值，并考虑竞争与加法次序。非线性后处理应在完整归约后应用，例如 `relu(sum(partials))`；各段先 ReLU 再相加会改变计算。

## 5. 不规则任务与负载均衡

### 5.1 先把不规则矩阵转换为任务列表

Grouped GEMM 或 MoE 中，不同矩阵可能有不同 tile 数。若三个矩阵各有 2、5、3 项任务，可以用前缀边界 `[0,2,7,10]` 定位：任务 6 在第二组，组内编号为 4。随后读取该组的地址、维度和步长，计算自己的输出 tile。

前缀表统一了编号，但每项任务的耗时仍可能因 K 长度、稀疏度或尾部而不同。上面的 `task=pid+kP` 平衡的是任务数；长度差异明显时，还要平衡工作量。

### 5.2 静态步进和动态领取的成本

四项不可拆的任务长度为 `[1,1,1,13]`，一人一项时最长执行者需要 13 单位时间。如果长任务可拆为独立单位任务，总计 16 单位工作，四个执行者可以各做 4 单位。

实际拆分可能引入部分结果合并。动态队列还需要计数器、原子领取和终止判断。较细任务改善尾部，较粗任务减少领取和合并成本；应把这两部分一起纳入比较。本章设备实验使用静态分配，动态队列留作这一机制的扩展。

## 6. 观察与局部练习

从工作区根目录、课程 GPU Python 环境运行：

```bash
python blog/examples/triton/work_distribution/observe.py --bench
```

[报告](../../../../../examples/triton/results/work_distribution/report.json)保存实际任务映射、20 组矩阵检查和七种配置的六轮计时；[实验说明](../../../../../examples/triton/work_distribution/README.md)给出产物导航。

1. 将 GROUP 改为 3，先列出 5×3 网格中的最后六项任务，再运行 `--group 3 --out .../runs/group3` 核对。解释实际组高在哪里进入坐标计算。
2. 对 Q=25、P=3，写出 program 2 的任务编号。若每个任务的 acc 在外层循环之前初始化、并带入下一项，会怎样改变输出？
3. 对 `M=N=64、K=65、S=4`，计算对齐后的 chunk、每段有效 K 范围和部分数组大小。指出哪些段只写零，以及哪些成本仍然存在。

## 7. 适用范围

GPU 为 RTX 4060 Laptop，目标 sm_89。数值验证使用小整数 FP16 输入和 FP32 累加，与 FP64 参考逐元素完全一致，并检查写入保护区。一般浮点输入在 split-K 后会改变加法分组，应按数值要求重新验证。

性能对照使用 CUDA Graph 设备计时、相同输入、复用输出和六轮交替顺序，编译与分配在外。Persistent 采用普通嵌套循环；它展示的是任务分配的一种具体实现。现代 persistent kernel 还可以结合 TMA、循环展开和 warp specialization，这些机制在后端章节分别展开。
