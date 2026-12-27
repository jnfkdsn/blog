---
description: 沿一个 64 行键值页跟踪两组线程的工作，区分直接写回与暂存，核对空段、对数底和合并偏移。
keywords: FlashMLA、warpgroup、LSE、分段合并、Split-KV
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import PageFlow from './PageFlow.vue'
</script>

# 稠密 MLA 的页内流水、局部输出与分段合并

编号为 2 的分区负责 B 的最后四页和 C 的第一页。跟踪其中一个线程块，读完 B 要留下什么，才能马上接着处理 C？答案取决于两种切分。**在一个线程块内，大家可以共同维护同一行的最大值。在不同线程块之间，要把各自独立归一化的结果再合并。**

## 一页 576 维历史有两种读法

先只看一个头组的 64 行查询和一个完整页。点积计算为

$$
[64,576]\,[576,64]\longrightarrow[64,64].
$$

概率乘值的形状则是

$$
[64,64]\,[64,512]\longrightarrow[64,512].
$$

第二个乘法的右操作数就在第一次搬来的那一页内。前 512 列以一种方向参与打分，又换一个方向被概率相乘。可以让共享内存里的同一块数据承担两次工作。代价是它的生存期要延续到第二次使用完成。

[SM90a 主循环](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L760-L836)里，`sK0`、`sK1` 是两份在轮换的页缓冲。沿通道方向，576 拆成九段 64。输出沿 512 列分成左右各 256 列。两个 warpgroup 分别维护左半和右半输出。只要把一个 $64\times256$ 的 FP32 累加块均匀摊给 128 个线程，每线程就有 128 个累加分量，还没计入分数和其他临时量。这解释了为什么分工值得做得如此细。

## 两页的权重怎样传给另一半输出

称相邻两页的未归一化指数权重为 $P_0,P_1$。从最终结果看，一对页在统一最大值下贡献

| 输出持有者 | 相邻两页实际提供的项 |
|---|---|
| warpgroup 0，左 256 列 | $P_0V_{0L}+P_1V_{1L}$ |
| warpgroup 1，右 256 列 | $P_0V_{0R}+P_1V_{1R}$ |

若组 0 先得到第 0 页的权重，就可以先算左上这一项。组 1 得到第 1 页的权重后也能算自己那一项。**两组都还缺一次来自对方的权重。** 这就是源码中的 `localP` 和 `remoteP`。这里的远近只表示权重来自哪个线程组，两个组仍在同一 CTA 中。

更细的依赖来自在线 softmax。用自然指数来写，假设组 0 使用的行最大值为 2，处理另一页后升到 5。组 0 先算的左侧分子必须乘 $e^{-3}$。换成代码中以 2 为底的分数，若换底后的最大值相差 3，校正系数就是 $2^{-3}$。如果组 0 还要把这页的权重交给组 1，交出去的权重也须采用相同基准。只修正左侧累加器，会让同一行的左右通道实际上用了不同的概率。

沿 [`wg0_scale_rP0` 和 `wg0_rescale_rO0`](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L786-L816)可见这两次修正。再沿[另一组的等待点](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L885-L927)看 `sP0Ready` 之后的乘法。数据依赖要求它等到权重就绪。缓冲复用还要求等待使用旧值的异步乘法，不可在发射后立刻覆盖。

## 为什么同一个点积有两种发射顺序

跟踪流水中间的一轮，假设还有下一对页。`sK0` 中第 0–3 片曾用作左半值，第 4–7 片用作右半值，第 8 片只用来打分。组 0 算完自己的左半，最早就能腾出前四片。右半还要等组 1 取得 `sP0` 并用完旧数据。`sK1` 上的关系恰好反过来，先用完的是右半。

因此，下一对页也可以分批搬进这两块空间。[组 0 的代码](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L786-L828)补两页的前四片，[组 1](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L923-L937)补后五片。看[点积函数](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L209-L255)的三个分支时，要按它们实际累加的分数来配对。

| 下一页所在的缓冲 | 执行者 | 同一份分数的九片怎样累加 |
|---|---|---|
| `sK0` | 组 0 | 阶段 0 先算 0–3，阶段 2 续算 4–8 |
| `sK1` | 组 1 | 阶段 1 先算 4–8，再算 0–3 |

改变片序让较早到达的数据先参与计算。每份分数都只用九片。[首轮与尾轮](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1100-L1177)还得处理第一次启动和最后只剩一页的情形。

同一个思路也解释了 `rQ8`。一片查询占 $64\times64\times2$ 字节，正好 8 KiB。查询要跨页反复使用，[`sP1` 却占用了查询第 8 片的空间](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L981-L987)。为此，内核在[第一次交接前](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1098-L1104)把这片查询存进寄存器。[第一次打分](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1105-L1156)有个细节。组 0 此时还能从 `sQ` 读齐九片，走 `no_pipeline` 分支。组 1 和后续流水中的点积则从 `rQ8` 取最后一片。

## 新页已经开始打分，旧页的乘法可以还没结束

把当前两页编号为 0 和 1，后面还有完整的 2 和 3。下图先停在交叠最明显的一刻。看 `sK0` 的前四片，组 0 已经用新页打分。再看同一行的后五片，组 1 还没有确认用完旧页。切到“两页打分”可以从头看一遍。

<PageFlow />

两组无需同时走到图中的同一步。尤其要分清[组 1 发出的两次通知](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L889-L920)。第一次 `sScale1Ready` 只说明缩放因子已经算好，此时甚至还没开始写 `sP1`。组 1 写好权重，用 `fence_view_async_shared` 让异步矩阵指令能看到这些写入，随后发射用 `sP0` 乘页 0 右半的指令。等到这次发射的通知 `rO1sP0sV0RIssued`，组 0 才会用 `sP1` 乘页 1 左半。

[第 18 章的等待规则](../attention/hopper.md)在这里有一个具体用途。`wait<N>` 允许最近提交的至多 $N$ 组矩阵工作尚未完成。$N$ 数的是[提交组](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group)，不直接数页、分片或线程束。两边的等待参数为什么不同？

- **组 1 的 `wait<1>`。** [两次乘值](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L894-L933)先读页 1 右半，再读页 0 右半。等到最多只剩最近一组时，页 1 右半必定读完，可以先装页 3。此时要装页 2 右半还得等 `wait<0>`。
- **组 0 的 `wait<4>`。** 读页 1 左半的乘法发射后，组 0 又提交了页 2 前四片的点积。[每一片单独提交一组](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L126-L145)。即使这四组还在执行，更早的那次乘值也已经读完，页 3 左半就能开始搬入。

要是把四片点积改成合在一组里提交，却仍然等 `wait<4>`，它就可能连旧的乘值一起放过。此时首先失效的是旧分片的生存期。反过来，允许覆盖只能证明旧读者已经离开。要消费新数据，还得由点积函数等待每一片自己的 TMA 屏障。

## 两半输出共用一个 softmax 分母

交叉乘值结束后，两组的分子都已包含两页的贡献。分母却按**谁给这页打分**来累加。组 0 的 `rL` 只累计它打过分的页，组 1 也一样。借用对方的权重乘值时，分母不再重复计数。

设最大值已经统一，两组对同一行累计的指数和分别为 2 和 1。若从左右两半各取一个通道，分子分别为 6 和 9，那么两边都要除以 $2+1=3$，得到 $(2,3)$。若各用自己的分母，就会得到 $(3,9)$。因此在[段内归约](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1185-L1209)的最后，内核先在线程束内加总一行的各份 `rL`，再通过共享内存把两组的结果相加。到这里，一个 CTA 才有了这段历史的完整分母。

## 只有一段的请求直接交付，多段请求保留什么

回到[三个请求](./schedule.md)。A 的工作都在分区 0，在线归约结束就可以直接写最终输出。B 被切成三段。每段的局部最大值一般不同，局部归一化的向量不能等权平均。

对段 $t$，令其概率分母为 $Z_t=\sum_{j\in t}e^{s_j}$，归一化读出为 $u_t$。对有效段保存 $u_t$ 和 $\ell_t=\log_2 Z_t$。实际计算用稳定形式。若内部最大值已换成以 2 为底的分数 $m_t$，局部分母是平移后的 $l_t$，则 $\ell_t=m_t+\log_2 l_t$。看[分段写回](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1240-L1262)，两者都以 FP32 暂存。

取三段的 $\ell$ 分别为 1、3、1，代表某一通道的局部读出分别为 1、4、7。给每段相同权重刚好会碰巧算对。把最后的 7 改成 1 就能看出区别。

$$
u=\frac{2\cdot1+8\cdot4+2\cdot1}{2+8+2}=3,\qquad
\frac{1+4+1}{3}=2 .
$$

[合并内核](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/smxx/decode/combine/combine.cu#L36-L121)先计算 $a=\max_t\ell_t$，再累加 $2^{\ell_t-a}$。最后给调用者的 LSE 用自然对数，需把以 2 为底的对数除以 $\log_2 e$。只一个段的请求在这里直接返回。它不会去读没有写过的临时槽。

## 对某些查询，分到的最后一页可能全不可见

换成一条长度为 65 的请求，最后两个位置一起查询，仍为 64 个查询头、一个 KV 头。[离线计划](../../../../../examples/inference-kernels/history/results/plan.txt)的 `empty local part` 一行把 $S$ 设为 16。于是 $X=2$，$P=8$，每份预算为 $6$。扣除切入请求的代价后恰够一页。分区 0 和 1 各得一页，另外六个分区没有工作。

只看分区 1。它对应两个 CTA，分别负责位置 63 和 64，各处理 64 个查询头。第二个 CTA 需要第 1 页的第一个键。第一个 CTA 只能看到前 64 个位置，分到的页范围经因果裁剪从 $[1,2)$ 缩为 $[1,1)$。两个 CTA 共用同一份计划，却只有一个对最后的答案有贡献。

**逻辑上为空的段仍可能做了一部分计算。** 这一版内核[裁剪右端](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1053-L1061)之后，仍用起始页号[发起第一份搬运](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1081-L1086)。在这个例子里，[第一个点积](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1111-L1147)的启动条件也成立。随后循环与尾部判断都跳过了这页的归约。按可见键数估算访存或矩阵工作量时，会漏掉这段启动开销。也不能因为归约为空就让页表里对应的地址失效。

为空的局部段给出零向量和 $-\infty$ 的局部对数质量。这样只要整行至少有一项，合并时权重恰为零。注意不要先对空段做 $0/0$ 得到 NaN，再指望乘零把它去掉。整行都空时需要另定输出约定。本节用例都保证整行非空。

## 临时空间按分区上界预留

回到 A、B、C 三条请求、四个分区的例子。[主机代码](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/dense_decode.cpp#L159-L169)为 $B+P$ 个段预留空间，因为各分区边界最多多切出 $P-1$ 段。本例预留七个，编号前缀和终点为六，A 还直接写回。每个临时槽容纳两行、64 头、每头 512 个输出分量和一个 LSE。预留量为

$$
7\times2\times64\times513\times4=1{,}838{,}592\ \text{字节}.
$$

预留空间、实际写入量和最终交付量是三个不同的数。选择分段粒度时，除了看主循环能否让更多 SM 工作，还要看 512 维向量要经过几次全局存储。
