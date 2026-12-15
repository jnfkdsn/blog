---
order: 40
title: 算法划分、融合与不规则工作
---

# 算法划分、融合与不规则工作

算子给出输入输出关系，kernel 算法把这个关系拆成可独立调度的工作。一个 program 处理多少数据、几个 kernel 完成计算、局部结果怎样合并，决定了后续编译器能优化的范围。建立这个边界，才能判断性能问题应从算法、布局还是指令实现入手。

## 1. 单个 program 的协作范围

短行求和可以由一个 program 读取整行，归约后写出一个结果。行太长时，寄存器和 shared 的需求可能限制这种做法。可以让每个 program 在循环里读多个小块，也可以让多个 program 各自产生局部和。

前一种方案的局部和始终属于同一个 program，循环携带它即可。后一种方案需要跨 program 合并：将部分和写入临时全局数组，由第二个 kernel 归约；或者在允许的语义下向预先初始化的输出原子累加。

| 方案 | 并行工作 | 额外成本 |
|---|---|---|
| 一行一个块 | 行之间并行 | 长行占用更多局部资源 |
| 一行一个循环 program | 行之间并行，行内分段 | 循环与逐段加载，单行并行度有限 |
| 多 program 分段 | 行内也跨块并行 | 临时存储、第二次启动，或原子竞争 |

选择依据包括行数、行长、数据类型、目标资源和允许的误差。行数很少而行长很大时，跨块划分可能提高设备利用率。

### 1.1 两阶段归约怎样交接

把一行分成每段八个元素。第一个 kernel 用 program 编号选择段，将每段的和写入独立位置；第二个 kernel 读取这些部分和，再合成总和：

```python
@triton.jit
def partial(x, parts, N, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    i = p * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, i < N, other=0.)
    tl.store(parts + p, tl.sum(v, 0))

@triton.jit
def merge(parts, out, P, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    v = tl.load(parts + i, i < P, other=0.)
    tl.store(out, tl.sum(v, 0))
```

取输入 `[0,1,…,16]`，宿主分配三个 FP32 的 `parts` 和一个 FP32 输出，在同一 stream 依次启动：

```python
partial[(3,)](x, parts, 17, BLOCK=8)
merge[(1,)](parts, out, 3, BLOCK=4)
```

第一个 kernel 得到 `parts=[28,92,16]`。第二个 kernel 读取这三个数，第四个位置填零，得到 `136`。同一 stream 上的启动顺序保证第二个 kernel 消费第一阶段完成的结果。各 program 的部分和写到不同地址，第一阶段内部无需相互等待。

这份中间存储占 `3×4=12` 字节，相比整行一次归约，多出部分和的 12 字节写入、12 字节读取以及一次 kernel 启动；收益机会是第一阶段三个 program 能独立执行。对于这个很小的输入，额外启动本身就值得警惕；设备收益要在目标问题规模上测量。

配套的[完整程序](../../../../../examples/triton/algorithm_partition/observe.py)同时实现整行、单 program 循环和上述两阶段版本。循环版的实际 TTIR 用 `scf.for ... iter_args` 保留一块八元素累加器，循环结束后归约；两阶段版则有两个函数，第一份 IR 中 `tt.get_program_id` 决定部分和的地址。改变 `num_warps` 会调整每个 program 内的工作，跨 kernel 的分工来自这两份程序和启动安排。

对长度 1、17、1000 的整数可精确表示输入，三个版本的 GPU 结果都与参考一致；长度 17 的部分和也逐项核对为 `[28,92,16]`，见[记录](../../../../../examples/triton/results/algorithm_partition/report.json)。这些数值检查验证了分工，尚未测量三种算法的性能。一般浮点输入还要按合并次序检查误差。

## 2. 融合改变中间结果的去向

设计算 `relu(x+y)*z`。分成两个 kernel 时，前一个将 `relu(x+y)` 写入全局数组，后一个再读取。放进一个 program 的表达式后，该中间值可以在本地直接使用，省去对应写读。

如果中间值被两个不同布局的消费者使用，融合还需要选择共同布局、转换或重算。若中间值很大且跨循环长期保留，寄存器压力也会增加。融合的收益因此取决于省掉的全局流量，与增加的计算、通信和活跃资源之间的关系。

Triton 通常在给定 kernel 内优化这些关系；跨 kernel 的合并需要上层生成器或作者提供新的程序。后续[布局传播与重算](../analysis/layout_propagation.md)会在这个范围内讨论细粒度决定。

### 2.1 中间结果可观察时如何融合

若函数返回 `a=relu(x+y)` 和 `r=a*z` 两个结果，a 必须具有调用者可读取的输出存储。一个融合 kernel 仍然可以先算局部 a，然后同时写出 a 与 r：

```text
v = relu(load(x,i) + load(y,i))
store(a,i,v)
store(r,i,v * load(z,i))
```

与两个 kernel 的方案相比，融合仍省去了第二个 kernel 对 a 的读取，以及一次启动；a 的输出写入则保留。对于 N 个 FP32，忽略缓存和其他开销，少读 `4N` 字节。如果只返回 r，还能继续省去 a 的 `4N` 字节写入。

若另一个消费者读取 `a[i+1]`，局部复用就要考虑该元素由谁持有。它可能需要线程交换、重新读取输入并重算，或中间存储。这是布局和通信进入融合成本的地方。

## 3. 分块 GEMM 与 split-K

矩阵乘 `C[M,N]=A[M,K]B[K,N]` 可以让一个 program 负责 `BM×BN` 的输出，沿 K 以 `BK` 为步长循环。每次读取 `BM×BK` 和 `BK×BN` 的输入，更新同一块累加器。

split-K 将 K 循环分给多个 program。每个 program 只完成一部分积，结果需要相加。这可以增加 M、N 较小时的并行度，却引入部分结果存储或原子操作，并改变浮点合并次序。`SPLIT_K` 成为搜索参数的前提，是 kernel 和宿主已经实现了这套协议。

## 4. 静态块形状怎样处理动态长度

`tl.arange(0,BLOCK)` 的长度需要编译时确定，并满足该操作的形状约束。实际有效长度可以运行时传入，通过 mask 表达。长度 1000 可用 1024 个逻辑位置处理，24 个位置被屏蔽。

浪费不仅是无效内存访问。mask 可以抑制访存，块内算术和资源安排仍可能按静态形状生成。处理长度 17 的行若统一选 1024，逻辑位置利用率很低。可按长度分桶，或为不同长度选择不同块参数。

稀疏和 MoE 进一步引入间接地址及不均匀任务长度。先由路由/分组阶段组织各组 token，再让 grouped GEMM kernel 找到本 program 对应的矩阵和块。这里既有索引开销，也有“部分组很大、部分组很小”的负载问题。缓存与线程布局只能解决其中一部分，任务分配另见[工作分配](../scheduling/work_distribution.md)。

### 4.1 二次幂块与任意有效长度

二次幂约束主要出现在静态块操作的形状和实现契约里：规则的位分解便于线程布局和交换树构造。外部张量长度仍可以是任意有效值，地址与 mask 将它放进静态块中。

对长度 `[17,33,1000]` 的三行，统一 BLOCK=1024 需要 3072 个逻辑位置，其中有效 1050 个；分别取 32、64、1024 则共有 1120 个位置。分桶减少填充，却可能增加 kernel 版本和启动组织成本。哪些算术会被优化掉，还取决于表达式和已知 mask，位置数只是第一层估计。

## 5. 从问题定位到候选方案

遇到长行归约变慢，先列出三个可比较的实现：整行一个块、单 program 分段循环、跨 program 两阶段。为每个实现写出输入读取次数、临时结果大小、kernel 数和同时活跃的局部值，再选择需要编译和测量的候选。这样搜索比较的是有解释的设计选择。

固定版本的[矩阵乘教程](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/03-matrix-multiplication.py)展示块算法和分组 program 次序；[持久化矩阵乘](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/09-persistent-matmul.py)展示另一类工作分配。读代码时先标出外层任务分配与内层 K 循环，随后再看 dot。

要观察本篇的三种归约组织，在 blog 根目录执行 `python examples/triton/algorithm_partition/observe.py`。输出包含四个 kernel 的真实编译产物；添加 `--check` 在 SM89 设备核对三种算法及部分和。临时输出位于 `examples/triton/runs/algorithm_partition/`，参考版本固定 Triton 3.8.0。

## 6. 推演

1. 只有两行、每行一百万个元素。用一行一个 program 会受什么并行度限制？分段方案需要保存多少个部分和？
2. 同一中间值还要作为函数输出返回，融合时应怎样保留这个可观察结果？
3. 为 split-K 增加候选值 4，除配置列表外，kernel 和宿主还需满足哪些条件？

接着阅读[静态决策与搜索](../tuning_runtime/static_search.md)，区分证明一个候选合法和判断它是否值得执行。
