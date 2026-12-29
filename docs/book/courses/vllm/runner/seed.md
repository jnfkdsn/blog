---
description: 推导给分数加噪再取最大值为何按目标概率采样，核对请求种子、逻辑位置、候选列与融合采样条件。
keywords: Gumbel-max、seed、随机采样、gumbel_sample、FlashInfer sampler
updated: 2026-12-29
pageClass: compact-tables
---

# Gumbel 采样的概率推导与请求级随机数

一次生成运行中，B 首次在批内排第二，下次排第一。若随机数流完全按当前行号分配，B 的随机选择就可能取决于另一条请求何时结束。如何在一批里并行抽样，又能为每条请求保留自己的随机选择？

先看本实验走的分支。它把采样改写成一次便于并行的最大值计算。不同批次能否对齐随机数，要看每个候选得到的噪声从何而来。

## 给每个候选加独立噪声为何等价于分类采样

设 $z_i$ 是经过处理的分数，先只考虑有限分数。对每个候选独立取 $U_i\sim\mathrm{Uniform}(0,1)$，令 $E_i=-\log U_i$。对 $t\ge0$ 有

$$
\begin{aligned}
\Pr(E_i>t)&=\Pr(U_i<e^{-t})\\
&=e^{-t}.
\end{aligned}
$$

所以 $E_i$ 服从速率为 1 的指数分布。再令 $T_i=E_i/e^{z_i}$，它的生存概率变为 $\exp(-e^{z_i}t)$。速率越大，越可能最先出现。记 $\lambda_i=e^{z_i}$，所有速率之和为 $\Lambda$。

第 $i$ 项要最早出现，必须同时满足两个条件。它自己在 $t$ 附近出现，概率密度为 $\lambda_i e^{-\lambda_i t}$。其余各项都要等到 $t$ 以后才出现。由独立性，后一个事件的概率是各自生存概率的乘积，即 $e^{-(\Lambda-\lambda_i)t}$。两者相乘，指数恰好合成 $-\Lambda t$。在所有可能的时间上积分，就得到第 $i$ 项最早出现的概率 $p_i$。

$$
\begin{aligned}
p_i
&=\int_0^\infty\lambda_i e^{-t\Lambda}\,dt\\
&=\lambda_i/\Lambda .
\end{aligned}
$$

这是所需的 softmax 概率。对 $T_i$ 取负对数，最小值变为最大值，比较量恰好是 $z_i-\log(-\log U_i)$。因此可以让每列得出一个带噪分数，分块取最大，再合并各块的赢家。被屏蔽的词元不参与竞争。这个推导使用理想独立连续变量，实际程序用有限位伪随机数和浮点运算近似它。

## 按请求种子、逻辑位置和词表列生成噪声

[请求登记](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/states.py#L60-L100)按槽保存温度与种子。用户没有指定请求种子时，这份实现还会生成一个值。只知道引擎初始化时的全局种子，不足以推断每个动态加入的请求拿到了哪个值。

[采样入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L133-L151)从被选的隐藏行取 `positions`。对第一个新词元，17 项提示给出的输入位置是 16。设备从[展开后的请求索引](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/gumbel.py#L238-L283)查槽号，再由槽取种子，位置按当前预测行读取，各词表列有各自的偏移。普通路径可以把一次噪声抽取理解为由**请求种子、预测所用输入位置、候选列**共同确定。批次行号用于找信息，没有直接充当用户种子。

[加噪内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/gumbel.py#L172-L212)为零温度保留贪心选择。正温度下，常用的 FP32 分支按 $1-U$ 的写法处理尾部精度。均匀变量的补数仍是均匀变量。每个块取胜后还有[跨块归并](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/gumbel.py#L363-L392)。想在另一套库里复现某个具体编号，仅实现同分布的公式还不够，随机数的构造与归并细节也会影响结果。

## 逐请求种子对融合采样的限制

[融合资格判断](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L310-L364)要考虑整批请求。即使系统安装了 FlashInfer，也可能因为有贪心请求、有逐请求种子、需要处理后的分数等原因，转向显式过滤再做 Gumbel 采样。本实验特意指定种子，`choice.fused` 为假。上章使用 FlashInfer 处理注意力，不能说明采样也由它完成。

[实测](../../../../../examples/vllm/results/runner/raw.txt)中，B 与 Long 同批，种子 42，得到 `[26081,1637,198]`。另一条 Repeat 使用同一输入和种子、单独运行，也得到这三个编号。将种子改为 123 单独运行，Other 得到 `[12095,198,785]`。前两个编号 26081、12095 在第一步各有一半机会。第一步不同以后，第二步连输入都变了。

B 与 Repeat 虽然生成串一致，第三项的原始对数概率分别约为 $-0.45153$ 和 $-0.45268$。随机数能对齐，分数却可能随批次改变。即使噪声完全相同，接近并列的候选也可能换位。第 15 章会先关掉随机采样，单独研究这部分差异。
