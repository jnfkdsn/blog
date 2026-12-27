---
description: 区分容量、有效长度和真实条目，沿 SM100 的索引变换、TMA 搬运、解量化到矩阵指令。
keywords: FlashMLA、稀疏索引、Split-KV、SM100、TMA gather4、反量化
updated: 2026-12-27
pageClass: compact-tables
---

# FlashMLA 如何调度、搬运和消费两组稀疏索引

沿用[上一节的参数顺序](./packed.md)，同一条请求从主缓存 `k_cache` 选 65 项，从附加缓存 `extra_k_cache` 选 63 项。合起来刚好 128。若一个块读 64 项，直觉上两块就够了。可是[这一版 FlashMLA 的 64 头内核](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L111-L148)给它安排了三块。

要找到第三块，从上游交给内核的两张索引表开始看。**一个块只按一种来源计算地址，使用一种格式解码。** 第一张表最后一块只有一项，余下 63 个位置不能交给另一张表。

## 能装多少项、计划处理多少项、实际多少项有效

在 [`98cea92` 的解码接口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L76-L110)中，`indices` 张量的形状为 `[批量, 新查询数, K]`。附加列表有自己的宽度 $K_e$。先区分三个数。

- $K,K_e$ 给出存放索引的容量。这里先选 128 和 576。
- `topk_length` 和 `extra_topk_length` 分别给出每个请求取多长的前缀。它们是一维数组，同一请求的多个新增查询共用长度。例中分别为 65、63。
- 在有效前缀内部也可以出现 $-1$。这些位置不参加 softmax。真正参与的条目数还可能少于 128。

传给解码器的索引是物理槽号。它不再使用传入的 `block_table` 和 `cache_seqlens` 补做翻译与因果检查。`causal` 必须为假，因果范围由生成列表的程序负责。**只用 $-1$ 作无效标记，调用前检查每个有效槽属于当前请求的可见历史。** 一个数字即使在整个池的容量以内，也可能已经属于另一条请求。预填充接口关于越界位置的说明不能挪到这个入口。

## 启用分段看容量，切出多少块看长度

[CUDA 入口](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L223-L243)用 $K+K_e>640$ 且没有启用 `enable_batch_invariant` 作为打开 Split-KV 路径的条件。这是特定实现的一项分派决定。设容量分别为 128、512，和恰好是 640，不进入。只把附加表容量增到 576，仍装相同的有效内容，就会进入分段路径。能进入不代表每条请求都要拆开。

设实际前缀长度为 $n,n_e$。对 64 头内核，按[调度代码](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu#L41-L66)得到每条请求的工作块数

$$
b=\max\left(1,\left\lceil n/64\right\rceil\right)
  +\left\lceil n_e/64\right\rceil .
$$

主列表即使为零长也保留一块，保证循环入口存在。这不会赋予任何无效位置概率。附加列表从新块开始。65 和 63 得到的三块中，各自最多有 64、1、63 项有效。

[主机端的两套配置](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L47-L115)都用 64 个索引一块。64 头取 $\max(1,\lfloor S/s\rfloor)$ 个分区，固定代价 5。128 头取 $\max(1,\lfloor S/(2s)\rfloor)$ 份，固定代价 3。这里 $S$ 是 SM 数，$s$ 是每请求新增行数。选择的内核实例也随头数改变，下文只追 64 头的一条路径。

[设备小实验](../../../../../examples/inference-kernels/history/meta_device.py)送入两条请求，有效长度依次为 $(65,63)$ 和 $(64,0)$，直接指定 16 个分区。计入每个请求一次固定开销后，工作总量是 $3+1+2\times5=14$，每份得到 $\lceil14/16\rceil+5=6$，恰能处理一段一块。前四份有工作，得到[段数前缀和](../../../../../examples/inference-kernels/history/results/meta.txt) `[0,3,4]`。这些数字来自独立运行的调度函数，未启动 SM100 的矩阵内核。

## 从一个物理槽号追到乘值结束

真正消费上述计划的是 [64 头稀疏主循环](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh)。一个 CTA 有三个 warpgroup。假设当前切到第一份附加块，里面存着上节讲的 FP4 行。

**生成坐标。** [编号为 7 的 warp](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L536-L596)用每线程两个整数取出 64 个索引。附加表从自己的第 0 块开始寻址。用附加页宽对槽号做商和余数，商决定物理页，余数决定页内行。再按页步长换成 TMA 的行坐标。每个线程同时标记本项是否在长度以内、是否为 $-1$。四个线程合成一字节的八个有效位。

这里有个直接影响分配的细节。程序按 `int2` 整块取索引，随后才判断有效性。[64 头内核的启动检查](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L673-L675)要求两张表的容量分别是 64 的倍数。把宽度补足后用 $-1$ 填充。不能只申请 65 个整数，再把有效长度 65 当成最后一次向量读取的内存保护。

**搬运原始行。** [warp 5 里的一个线程](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L507-L535)等待坐标可用、原始缓冲空闲，然后按四行一组发射 `tma_gather4`。一次处理 64 行就有 16 组坐标。FP4 这边搬来的仍是打包数据与尺度。有效位还要交给处理分数的线程，不能在发射搬运后立刻覆盖。

**解码并做两次矩阵乘法。** [最后一组线程](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L624-L664)等两个条件。新原始行已到达，上一轮对该槽解码结果的乘值也已经结束。随后按格式恢复数值。[矩阵发射一侧](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L479-L502)先把解码内容当作键，发起 QK。第 0 组等待分数和有效位，得到能参与乘值的权重。矩阵一侧再从另一种布局看同一份解码内容，完成乘值。

可把这两份存储分开追踪。原始缓冲的最后一个读者是解码程序。解码缓冲在 QK 完成后仍有读者，必须留到加权值的矩阵乘法完成。若错误地只等 QK，分数可能完全正确，收集到的值却来自下一块。这和[第 18 章 TMEM 的生存期](../attention/tmem.md)有相同的判断依据。

## 合并与计划复用的边界

[写回分支](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L297-L374)对单段直接加入注意力汇点的分母贡献。多段先交付不含汇点的局部归一化结果，等[合并调用](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/sparse_decode.cpp#L418-L447)统一处理。若只比最终 LSE，仍然不能发现把汇点重复计入输出的问题。

还有一种情况会让对照程序误报。若该查询的两张表里都没有任何有效项，真实键的指数和为零，数学上的对数为 $-\infty$。[64 头内核的局部段](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L283-L306)用以 2 为底的对数，空段保留 $-\infty$，这样它和其他有效段合并时权重为零。同一处代码对**不分段、直接写回的全空行**却把外部 LSE 设为 $+\infty$，并把[输出系数置零](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L330)。这里的正无穷是接口标记。`packed.py` 中的对数遵循数学定义，做接口测试时要单独处理全空行。

计划可以跨查询内容使用，但要遵循[包装器的复用约定](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L87-L103)。保持形状、模式、两组有效长度的**值**等条件不变。接口会比对部分配置，不会逐项重新检查两张长度数组。主表由 64 增到 65 项时，附加块的起点都可能随之移动。旧计划即使还能容纳新列表，也不意味着它能覆盖新的访问范围。

到这里仍有一个上游问题。索引表交给算子以后，负责写下一轮的程序什么时候可以重用它指向的行？窗口滚动、压缩组完成和请求回退都会改变答案。
