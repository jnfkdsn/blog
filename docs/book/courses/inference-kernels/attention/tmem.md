---
description: 跟踪两个查询块与三个键值块，判断分数何时能被覆盖、旧输出何时能累加、最后一次值乘法由谁等完。
keywords: FlashAttention-4、Blackwell、双查询块、TMEM、tcgen05、Softmax、校正
updated: 2026-12-26
pageClass: compact-tables
---

<script setup>
import TmemLife from './TmemLife.vue'
</script>

# FlashAttention-4 的双查询块流水与 TMEM 生存期

一个查询块算完 $QK^\top$，矩阵单元暂时没有它的下一份乘法可做。它需要等 Softmax 线程求出权重，才能乘 V。如果继续算同一批查询与下一块 K 的分数，刚写好的分数放在哪里？

[FlashAttention-4 论文图 1 与第 3.1.2 节](https://proceedings.mlsys.org/paper_files/paper/2026/file/ae8b0b5838ba510daff1198474e7b984-Paper-Conference.pdf#page=7)给矩阵单元安排了另一份工作。让两块查询 A、B 各有 128 行，读取同样的键和值。算完 A 的分数，立即用同一块 K 去算 B。两块查询的行最大值、行和与累加向量互不依赖。算 B 的这段时间，就是 A 可以用来推进 Softmax 的一段时间。

下文只跟踪一个 SM 上的常规双查询块路径。查询宽、键块宽、值宽都是 128，输入为 BF16。源码取 `q_stage=2`、单 CTA、关闭 `use_s_ping_pong` 的稠密分支。这里的两个查询阶段和代码里另设的这个专用开关是两件事。

## 剩下的 128 KiB 分给谁

在 TMEM 中，按 128 行、每行每列 32 位计，一列占 512 字节。两块 FP32 输出各占 128 列。它们要跨越所有键块累加，不能拿出来暂存分数。剩下 256 列，有两种正好放得下的分配。

| 放法 | FP32 分数 S | BF16 权重 P | 谁必须等待 |
|---|---|---|---|
| 共用一个分数区 | 一份，128 列 | 两份，各 64 列 | B 写分数前，等 A 读完 S |
| 每块查询一个分数区 | 两份，各 128 列 | 分别复用 S 的后 64 列 | A 写下一份分数前，等 A 的 P 被用完，B 同理 |

第一种放法也能流水。只要 A 把分数取到寄存器，B 就能写，不用等 A 把指数全部算完。优势是 P 有专用位置，旧 P 还在用时，有可能提前写另一份 S。代价出现在启动时，第二次分数乘法可能要等普通线程把第一份取走。

第二种把等待挪到了同一查询块的两轮之间。启动时 A、B 可以接连写两块分数。随后只要把 A 的值乘法排在 A 的下一次分数乘法之前，就有机会把这次等待藏在本来要做的乘法里。

[实际列偏移](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L519-L545)采用后一种分配。以 A 为例，S 占第 0–127 列，P 占第 64–127 列。每个 32 位位置放两个 BF16。图中把源码里累加输出的 O 记作 U，沿用第 16 章的约定，强调它还没除以行和。下标 0、1、2 表示处理键值块的先后。图中的 $\alpha$ 用来把已有分子换到新的行尺度。

<TmemLife />

## 一个键块的两次交接

对 A 中的一行，按处理顺序给键值块编号 $j=0,1,2$。实现可以从高位置往低位置扫，所以编号只表示先后。省略掩码和缩放的记号，令 $m_j$ 是这一轮选用的行尺度，$P_j=\exp(S_j-m_j)$，$\alpha_j=\exp(m_{j-1}-m_j)$。分子与分母应满足

$$
U_j=\alpha_j U_{j-1}+P_jV_j,\qquad
\ell_j=\alpha_j\ell_{j-1}+\sum_t P_{j,t}.
$$

第一轮没有旧贡献。下文用实数式子跟踪依赖，实际乘 V 前的 P 还会舍入到 BF16。

**第一次交接把分数从矩阵单元送给 Softmax 组。** 负责矩阵指令的 warp 等 Q、K 到达，发出乘法，安排完成通知。每个查询块有一组 128 个 Softmax 线程，每线程把一行分数从 TMEM 读进寄存器。现在它可以独立求最大值，决定新尺度，再把校正因子送给另一组线程。

**第二次交接把权重和校正后的分子交回矩阵单元。** 此时有两条可以并行的工作。Softmax 组继续算指数、转换、写回 P，更新行和。校正组用 $\alpha_j$ 调整上一轮的 U。若尺度没有变，可以保留原值。实际[校正代码](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3594-L3629)在 warp 内投票。只要有一行需要校正，同一束里没换尺度的行也可能执行一次乘 1。等 P 的相应部分就绪、旧分子已经处于新尺度、对应的 V 也可读，才能推进值乘法。这里不需要等最终行和，直到归一化才会用它。

只等 P 会怎样？先用每轮取运行最大值的数学版本，不应用前篇的阈值。取旧分子的一项为 8，$\alpha_j=1/2$，本轮贡献为 6。先调尺度再加，得到 $4+6=10$。提前加上新贡献再把整块乘以 $1/2$，得到 7。矩阵指令的所有输入都可能已经可读，写入的累加器却还不能接收这次结果。

[源码中三条流水的定义](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L1405-L1434)可以按这个依赖来读。`pipeline_s_p_o` 正向通知 S 就绪，反向由 Softmax 组和校正组共同满足条件。`pipeline_p_lastsplit` 单独通知 P 的最后一部分。`pipeline_o_acc` 把值乘法的完成消息交给校正组。

还有一条只在普通线程之间传递统计量的通路。Softmax 组把[中间轮的校正因子](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3343-L3352)和[最后的行和](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3170-L3178)先后放入 `sScale`。普通 BF16 分支通过 [`sm_stats_commit` 和 `sm_stats_wait`](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L4299-L4325)按阶段和 warp 编号选择命名屏障。它只能说明行统计量已经可读。

## 为什么 128 列权重要分成 96 和 32 两次写

一行 128 个 FP32 分数就需要 128 个 32 位寄存器。若还要把整行 BF16 转换结果一直留在手上，光打包的结果就可能再占 64 个。两组 Softmax 线程之外，校正、搬运和矩阵指令也需要线程和寄存器。论文提出先送走四分之三的权重，缩短部分结果需要保留的时间，并让值乘法提前开始。

这里切的是 **128 个键构成的归约轴**。第一个阶段为每一列输出累加前 96 个键的贡献，第二个阶段仍然更新同一批输出。用半开区间表示就是

$$
\begin{aligned}
U' &= \alpha_j U_{j-1}+P_j[0:96]\,V_j[0:96,:],\\
U_j &= U'+P_j[96:128]\,V_j[96:128,:].
\end{aligned}
$$

两段共用从整行得到的尺度。因此即使先写前 96 列，也不能只看这 96 个分数来求本轮的行最大值。

[写入端](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3371-L3400)的注释用“半”来称呼两段。真正的[分界参数](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L270-L276)是四分之三再向下对齐到 32。第一次存入 48 个物理列并执行存储栅栏，发出首段信号。再存 16 列，发出尾段信号。另一侧的[矩阵指令生成器](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/blackwell_helpers.py#L575-L647)把 96 除以指令的归约宽度，恰在两组指令中间插入屏障等待。尾段尚未写好时，前段可以算，后段必须停。

代码先调用指数转换，再分段存储。由此可以确定两次交付的位置。编译后到底少占几个寄存器、前段与尾段在时间上重叠多少，需要看生成指令与实机，不能把 48 列直接当作节省的寄存器数。

[行级复算](../../../../../examples/inference-kernels/attention/handoff.py)还展示了一个容易漏检的错误。推迟校正，先加前 96 个键的贡献，校正后再加最后 32 个。A 的输出错了，B 却仍然完全正确。原因是测试中 B 的最大值出现在第一块，以后每一轮的 $\alpha$ 都为 1。只拿这样的输入做对照，无法检验校正顺序。程序还用同一行检验[阈值 8 的条件校正](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L2961-L2971)。以 2 为底，A 的三块最大值为 6、11、16。每轮换尺度，两次因子都是 $1/32$。若允许落后 8，第二块仍用 6，第三块才从 6 跳到 16，两次因子就成了 $1$ 和 $1/1024$。正确顺序下两次结果都约为 315.643。延迟校正却分别得到 92.136 和 89.257。程序用 2 的整数次幂与有理数排除了舍入误差，只检验递推，不模拟 BF16 舍入或设备同步。

## 为什么最后一次值乘法需要单独通知

顺着[矩阵 warp 的主循环](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L2535-L2676)看图中三块键值。把同一次值乘法的两段合记为 PV。

| 阶段 | 矩阵运算的次序 |
|---|---|
| 启动 | A 算 QK₀，B 算 QK₀ |
| 第一轮交错 | A 算 PV₀、QK₁，B 算 PV₀、QK₁ |
| 第二轮交错 | A 算 PV₁、QK₂，B 算 PV₁、QK₂ |
| 排空 | A 算 PV₂，B 算 PV₂ |

沿 A 追一次。PV₀ 用完 P₀ 后，QK₁ 才能在同一位置写 S₁。Softmax 组收到 S₁ 就绪才能求出 $\alpha_1$。所以当校正组收到这个因子时，PV₀ 已经更新完 U。中间轮可以利用这条顺序，省去一次专门通知。沿键值缓冲看则不同，A 做完 PV₀，B 还要读同一个 V₀。这份缓冲必须等两者都读完才能回收。

最后没有 QK₃。若仍然指望从下一份分数得知 PV₂ 已完成，等不到通知。如果拿到最后的行和就直接除，分子里又可能缺少最后一块。于是矩阵 warp 在最后一次 PV 之后显式提交输出完成信号。[校正组](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3656-L3714)既拿到最终行和，又等到分子完成，才归一化写回。

读论文和代码时还有两处差别。论文讨论了借用 TMEM 空间传递统计量，也描述了错开两组指数计算的显式同步。这个版本的普通分支把[校正因子写进共享存储的 `sScale`](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L3343-L3352)，而[指数阶段之间的屏障开关](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L364-L376)设为关闭。由此能核实数据依赖和代码选择，无法断言两组在 B200 上实际错开了多少周期。

这套流水依靠充足的查询行提供独立工作。换到单条请求只生成一行时，给它再留一份分数空间也凑不出第二块查询。[解码的并行度](../decoding/group.md)需要从头分组和历史切分中寻找。
