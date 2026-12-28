---
description: 还原 GQA 的头分组、并行度估计、候选过滤与部分结果工作区，解释 7 条和 8 条的分界。
keywords: Split-KV、FlashAttention、GQA、工作区、波次、分派
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import SplitScore from './SplitScore.vue'
</script>

# 从 FlashAttention 的分派公式推算 Split-KV 段数

单行解码时，每个查询能独立处理很长的历史，却只有很少的查询可供并行。Split-KV 将历史分开，各段先得到局部结果，再把它们归并。它用额外缓冲与合并工作换取更多可以同时运行的块。段数大到一定程度，新增的块只会让最后一批工作更零碎。

PyTorch 2.9 这条 Flash 路径用一个很短的启发式程序选择段数。要复算它，先要找准它眼里的“一个任务”。

## 十五个查询头为什么只算五组

[输入变换](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L432-L448)处理单查询、多个查询头共享 KV 头、没有局部窗口、没有 dropout、头宽满足对齐等情况。这里满足分支条件。把查询头号写成 $h=3g+j$，其中 $g=0,\ldots,4$ 对应 KV 头，$j=0,1,2$ 对应组内查询。

外部接口的 Q 是 $[B,15,1,64]$。[进入 Flash 实现之前](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/aten/src/ATen/native/transformers/cuda/attention.cu#L731-L759)，先交换第 1、2 轴得到 $[B,1,15,64]$。再拆开头轴并转置，得到 $[B,3,5,64]$。按原来 Q 的坐标，转换后 $Q'[b,j,g,d]=Q[b,3g+j,0,d]$。原来属于一个位置的三个组内查询沿查询长度方向排在一起，可以共用同一组 K、V。三个查询仍然各自计算注意力，时间上没有新增两个位置。

在[估算段数](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L327-L354)时，查询方向按 64 取整，三个查询只占一块，未拆分时任务数 $u=B\times5\times\lceil3/64\rceil=5B$。头宽 64 对应键方向每块 256 项，历史长 2177 得到 $N=\lceil2177/256\rceil=9$ 块。

## 先判断是否有必要拆，再估计最后一波装得多满

[选择函数](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L290-L325)收到的并行容量参数 $P$ 取 SM 数的两倍，本机为 $2\times24=48$。这是代码写定的估计，不能替代按共享内存、寄存器和线程数计算真实驻留量。

当 $u\ge0.8P$，直接返回 1。八条时 $u=40$，超过 38.4。七条时 $u=35$，需要比较多个候选。段数 $s$ 不超过 $\min(128,P,N)$。每段要处理至多 $\lceil N/s\rceil$ 个键块。如果相比 $s-1$ 没有减少这个数，就跳过该候选。例如 9 块分 3 段和 4 段都按每段最多 3 块安排，多申请一段也缩不短最长段。剩下的是 $1,2,3,5,9$。

分成 $s$ 段，估计有 $us$ 个任务。假定一波容得下 $P$ 个等价任务，要 $\lceil us/P\rceil$ 波才能执行完。总槽位中被用到的比例为

$$
E(s)=\frac{us}{P\lceil us/P\rceil}.
$$

算法挑出达到最高分 85% 的**最小段数**。对于七条，$s=1,2,3$ 都只有约 72.9%。$s=9$ 得到 $315/336=93.75\%$，所以门槛为约 79.69%。五段得到 $175/192=91.15\%$，是第一个达到门槛的候选。四条时，两段已经有 $40/48=83.33\%$，同样过线。

<SplitScore />

## 多出来的工作区要存什么

对同一个查询，设第 $a$ 段的分数是 $z_j$，局部归一化因子的对数是 $\ell_a=\log\sum_{j\in a}e^{z_j}$，局部输出为 $o_a$。整行输出满足

$$
o=\sum_a \exp(\ell_a-\ell)\,o_a,\qquad
\ell=\log\sum_a e^{\ell_a}.
$$

把每个局部输出展开，其中分母 $e^{\ell_a}$ 与权重的分子抵消，就得到整个历史上的 softmax 加权和。要让直接平均对任意局部输出都正确，必须让各段的归一化权重相同。如果所有 V 都相同，各段碰巧得到一样的输出，即使权重算错也能通过检查。实现还要稳定地计算对数和，并让空段贡献零。

这也解释了为什么源码为每段每个查询保留一个标量及一个向量。本例头宽对齐后仍是 64，七条五段的两块 FP32 暂存合计

$$
4\times5\times7\times5\times3\times(1+64)=136500\ \text{字节}.
$$

四条两段时只需 31200 字节。八条直接走普通前向，不需要这两块分段暂存。数字来自分配形状，不含其他返回值和分配器取整。段数公式也没有测内存带宽、合并开销和尾段的实际长度。到[第 12 章](./padding.md)，会在七条有效请求上专门检验，减少一次合并到底省不省时间。
