---
order: 30
title: Attention：在线归约、融合与存储代价
---

# Attention：在线归约、融合与存储代价

Attention 的两次矩阵乘之间夹着一次按行 Softmax：

$$
X=QK^T/\sqrt D,\qquad P=\operatorname{softmax}(X),\qquad O=PV.
$$

单头 Q、K、V 都是 `S×D` 时，X、P 各有 `S²` 个元素。直接分三步计算，需要把这两个矩阵写出，再交给下一个 kernel 读取。**在线 Attention 改变了中间结果的保存方式：一次处理一块 key，把它对输出的贡献立即合入累加器，循环之间只保留每行统计量和输出部分和。**

这项算法选择把前面的归约、矩阵布局、shared 和流水接到了一起。下面先推导哪些状态足以代替完整分数矩阵，再看实际矩阵实现：第一条 `dot` 的结果怎样经过 Softmax、转换为第二条 `dot` 的输入，以及这些变化带来的存储和执行成本。

## 1. 在线 Softmax 的三个状态

### 1.1 保存已经处理过的贡献

先固定一个 query 行。设已处理的 key 集合为 A，分数为 `x[j]`，对应 V 的第 j 行为向量 `V[j,:]`。保存：

$$
m=\max_{j\in A}x_j,\quad
l=\sum_{j\in A}e^{x_j-m},\quad
o=\sum_{j\in A}e^{x_j-m}V_{j,:}.
$$

m 是稳定计算指数所用的基准，l 是尚未归一化的权重和，o 是使用相同权重得到的向量部分和。如果 A 已经包含所有有效 key，输出就是 `o/l`。

新一块 B 到来后，它可能带来更大的最大值。令：

$$
m'=\max(m,\max_{j\in B}x_j),\qquad
\alpha=e^{m-m'},\qquad p_j=e^{x_j-m'}.
$$

旧权重换到新基准时，有 `exp(x-m') = exp(m-m') × exp(x-m)`。因此分母和向量分子都乘同一个 alpha：

$$
l'=\alpha l+\sum_{j\in B}p_j,\qquad
o'=\alpha o+\sum_{j\in B}p_jV_{j,:}.
$$

合并后，m'、l'、o' 恰好表示 A∪B 的统计量。新块的分数完成贡献后便可释放，下一轮继续用这三个状态。多个 query 同时计算时，它们的形状分别为 `[BQ]、[BQ]、[BQ,D]`。

![在线 Attention 的尺度与状态更新](../images/online_attention_state.svg)

图中旧状态与新块共同确定 m'。新块按 m' 计算权重，旧贡献乘 alpha，再合入 l'、o'。初始 `m=-∞、l=0、o=0`；第一块含有效 key 时，m' 有限、alpha 为 0，状态由第一块贡献建立。

### 1.2 只修正分母会发生什么

取两个等长的 key 块：第一块分数全为 0、V 全为 2，第二块分数全为 4、V 全为 4。略去共同块长，第一轮状态为 `(m,l,o)=(0,1,2)`。第二轮应得到：

$$
(m',l',o')=(4,e^{-4}+1,2e^{-4}+4),\qquad O\approx3.964028.
$$

若第二轮漏掉 `o *= alpha`，分子变成 `2+4`，输出约为 5.892083，甚至超出了两个 V 值的范围 `[2,4]`。实际 GPU 对照得到正确版本 `3.9640274`、缺失缩放版本 `5.8920827`。这项修正维持了分子和分母的共同尺度。

## 2. 一块 query 对应两次矩阵乘

### 2.1 分块关系与实现

一个 program 负责 BQ 行 query，沿 key 维每次读取 BK 行 K、V。每轮有两次矩阵乘：

| 计算 | 左操作数 | 右操作数 | 结果及用途 |
|---|---|---|---|
| QKᵀ | `[BQ,D]` | `[D,BK]` | `[BQ,BK]` 分数，沿 BK 求最大值和指数和 |
| pV | `[BQ,BK]` | `[BK,D]` | `[BQ,D]` 输出贡献，累加到 o |

同一块 K、V 被 BQ 个 query 使用；Q 块跨 key 循环复用。输出累加器要一直保留到最后。BQ 扩大会提高 K/V 的复用，也增加长期活跃的输出值；BK 扩大会减少循环次数，同时扩大分数块和搬运缓冲。

[实验实现](../../../../../examples/triton/attention_pipeline/observe.py)使用连续单头 FP16 输入、FP32 输出，D 取 32 或 64：

```python
@triton.jit
def attention(q, k, v, out, S: tl.constexpr, D: tl.constexpr,
              BQ: tl.constexpr, BK: tl.constexpr, CAUSAL: tl.constexpr):
    rows = tl.program_id(0) * BQ + tl.arange(0, BQ)
    cols = tl.arange(0, BK)
    d = tl.arange(0, D)
    qv = tl.load(q + rows[:, None] * D + d[None, :], rows[:, None] < S, other=0)
    maximum = tl.full((BQ,), -float('inf'), tl.float32)
    total = tl.full((BQ,), 0, tl.float32)
    acc = tl.full((BQ, D), 0, tl.float32)
    end = S
    if CAUSAL:
        end = tl.minimum(S, (tl.program_id(0) + 1) * BQ)
    for start in range(0, end, BK):
        keys = start + cols
        kv = tl.load(k + d[:, None] + keys[None, :] * D, keys[None, :] < S, other=0)
        score = tl.dot(qv, kv) * (1.4426950408889634 / math.sqrt(D))
        valid = keys[None, :] < S
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        score = tl.where(valid, score, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp2(maximum - new_max)
        p = tl.exp2(score - new_max[:, None])
        vv = tl.load(v + keys[:, None] * D + d[None, :], keys[:, None] < S, other=0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), vv, acc)
        total = total * alpha + tl.sum(p, 1)
        maximum = new_max
    result = acc / total[:, None]
    tl.store(out + rows[:, None] * D + d[None, :], result, rows[:, None] < S)

```

K 的指针表达式 `d[:,None] + keys[None,:] * D` 把行主序 K 按转置方向读成 `[D,BK]`，无需预先生成全局转置矩阵。`rows、keys` 分别指定 query、key 的全局位置；`valid` 指定哪些分数参与 Softmax。

循环中的 `maximum、total、acc` 对应前面的 m、l、o。每轮先计算新基准和当前 p，再缩放旧 acc、执行 pV，最后更新 total、maximum。循环退出后统一除以 total。program 网格为 `ceil(S/BQ)`，每个有效输出行只由一个 program 写入。

### 2.2 指数尺度与矩阵输入精度

代码使用 `exp2`。为保持原定义，分数先乘 `log2(e)/sqrt(D)`：`2^(x·log2(e))=exp(x)`。maximum 和 alpha 也使用这个变换后的尺度，所以所有指数仍保持相同权重关系。

QK 的 FP16 输入产生 FP32 分数；最大值、指数和、acc 也以 FP32 计算。p 进入第二次矩阵乘时转成 FP16，从而使用 FP16 MMA；total 则由转换前的 FP32 p 求和。这里的 p 是**当前尺度下尚未归一化的权重块**，最终概率需要除以全部 key 的 l。

因此，实际结果同时受到矩阵乘舍入、指数近似、p 的 FP16 转换和分块求和顺序影响。验证参考直接从已存储的 FP16 Q/K/V 转到 FP64，计算完整 Attention；这样可以观察 kernel 本身的误差。

## 3. 从两条 dot 追到循环状态

展示 IR 的主配置为 `S=128、D=32、BQ=16、BK=32`，4 warp、3 阶段，目标 `sm_89`。一个 program 依次处理四块 key。完整过程保存在[阶段结果](../../../../../examples/triton/results/attention_pipeline/q16_k32/prepared.mlir)。

### 3.1 分数布局决定归约范围

矩阵优化后，两次 dot 都使用 `#mma`，其 `warpsPerCTA=[1,4]`。四个 warp 沿矩阵列方向分工。第一条 dot 的结果是 `16×32` 分数矩阵，四个 warp 共同持有同一批 query 的不同 key 分数。

分数经缩放和 mask 后成为 `%58`，行最大值由这段真实 IR 计算：

```mlir
      %59 = "tt.reduce"(%58) <{axis = 1 : i32}> ({
      ^bb0(%arg8: f32, %arg9: f32):
        %85 = arith.maxnumf %arg8, %arg9 : f32
        tt.reduce.return %85 : f32
      }) : (tensor<16x32xf32, #mma>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %60 = arith.maxnumf %arg5, %59 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %61 = arith.subf %arg5, %60 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %62 = math.exp2 %61 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>
```

`axis=1` 合并 key 维；结果保留 16 个 query 行，编码为从父矩阵去掉第 1 维的 Slice。`%arg5` 是上一轮 m，`%60` 是 m'，`%62` 是 alpha。m' 随后扩展回 `[16,1]` 并广播到 `[16,32]`，每行分数减去自己的基准，得到 p。

这项归约涉及线程内、warp 内和跨 warp 合并。[真实 PTX](../../../../../examples/triton/results/attention_pipeline/q16_k32/kernel.ptx)含 `shfl.sync.bfly`，以及 shared 存取和屏障：四个 warp 的局部最大值需要汇合，才能供整行使用。后面的指数和使用同一行范围，合并操作换为加法。

### 3.2 输出缩放与第二条 dot

`%66` 是 FP32 p，`%76` 是广播后的 alpha，`%arg7` 是旧 acc。第二次矩阵乘之前执行：

```mlir
      %77 = arith.mulf %arg7, %76 : tensor<16x32xf32, #mma>
      %78 = arith.truncf %66 : tensor<16x32xf32, #mma> to tensor<16x32xf16, #mma>
      %79 = ttg.convert_layout %78 : tensor<16x32xf16, #mma> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %80 = ttg.convert_layout %74 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %81 = tt.dot %79, %80, %77, inputPrecision = tf32 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x32xf32, #mma>
```

`%77` 把旧贡献改到新尺度。p 完成精度转换后，还要从矩阵结果编码转为左操作数编码；V 则转为右操作数。第二条 dot 以 `%77` 为累加初值，计算 `pV + alpha·acc`。

同一轮里，total 乘 alpha，再加上 `%66` 的行和。三个更新值一起进入 `scf.yield`：

```mlir
      scf.yield %60, %84, %81 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16xf32, #ttg.slice<{dim = 1, parent = #mma}>>, tensor<16x32xf32, #mma>
```

循环的三个结果依次为最终 m、l、o；循环外取第 2 个结果 l，广播后除第 3 个结果 o，再写回。这条 SSA 链把在线公式完整保留在 IR 中。

### 3.3 固定版本源码中的同一递推

[官方 `_attn_fwd_inner`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/06-fused-attention.py#L47)也按“QK → 行统计 → 缩放旧 acc → pV → 更新状态”执行。其中 p 经 `p.to(dtype)` 准备成矩阵输入类型后，直接更新累加器：

```python
        acc = tl.dot(p, v, acc)
```

dtype 选择第二次矩阵乘的输入精度，acc 已在前面乘过 alpha。状态更新放在循环尾部，同时让旧值的使用结束并产生下一轮值。官方版本还围绕描述符、不同架构和 warp 分工展开；当前实现保留相同在线递推，用普通指针加载接到已有的编译章节。

## 4. 两次矩阵乘之间的片上数据通路

### 4.1 p 从结果片段变成输入片段

第一条 dot 按输出矩阵分配分数，每个 warp 只持有部分 key。第二条 dot 把 key 作为归约维，需要按左操作数片段取得 p。于是 `%79` 的布局转换需要在线程之间交换数据。

后续 Pass 把它落实为 shared 暂存和重新装载。[完整后端并完成分配的 IR](../../../../../examples/triton/results/attention_pipeline/q16_k32/allocated.mlir)中：

```mlir
      %110 = arith.truncf %105 : tensor<16x32xf32, #mma> to tensor<16x32xf16, #mma>
      %111 = ttg.local_alloc %110 {allocation.offset = 9216 : i32} : (tensor<16x32xf16, #mma>) -> !ttg.memdesc<16x32xf16, #shared, #smem>
      %112 = ttg.local_load %111 : !ttg.memdesc<16x32xf16, #shared, #smem> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
```

第一步把 p 写到按 Shared 编码组织的地址；第二步让矩阵输入线程读出需要的片段。相邻归约也借助 shared 汇合各 warp 的结果。它们的生命期错开，因此分配器让两次归约 scratch 与 p 的暂存复用 offset 9216。

完整分数和概率矩阵的全局读写被消除了，当前块的片上重排仍在承担数据交接。这个区别能解释为什么融合后的 kernel 还会出现 `st.shared`、`ldmatrix` 和 `bar.sync`。

### 4.2 K/V 多缓冲与长期保存的 Q

Q 块在循环之前从 global 读取一次，保存到 shared；循环中重新装载矩阵片段。K/V 则沿 key 维不断变化，后端为它们建立双槽缓冲，通过 `async_copy_global_to_local → commit → wait → local_load` 供给两条 dot。

主配置的分配为：

| 对象 | 形状与类型 | 起始偏移 | 占用字节 |
|---|---|---:|---:|
| K 双槽 | `2×32×32` FP16 | 0 | 4096 |
| V 双槽 | `2×32×32` FP16 | 4096 | 4096 |
| Q | `16×32` FP16 | 8192 | 1024 |
| p 暂存及归约 scratch | 生命周期复用的区域 | 9216 | 1024 |
| 整个 CTA | | | **10240** |

展开后的循环携带 m/l/acc、读写槽索引和异步 token。相同 key 块的 K、V 就绪后，先生成分数及 p，再完成 pV；未来块搬运与当前计算按依赖交错。临时分数大小为 `BQ×BK`，循环状态大小主要由 `BQ×D` 决定，均由 tile 参数控制。

主例 PTX 的循环体包含四条 `mma.sync.aligned.m16n8k16...f32.f16.f16.f32`：QK 沿 D=32 分两次 K=16 累加，pV 沿 BK=32 也分两次。指数使用 `ex2.approx.ftz.f32`。块统计、矩阵输入转换、两组 MMA 和最终写回由同一个 kernel 完成。

## 5. 因果范围、尾部与算法分工

因果 Attention 的有效集合为 `key ≤ query`。对 query 行 32..47，BK=32 时，需要 key 块 0..31 和 32..63。后一块仍需逐元素 mask：query 32 只能使用其中的 key 32，query 47 可使用 32..47。key 64 之后的块对整组 query 都无贡献，可以直接跳过。

代码中的 `end=min(S,(pid+1)*BQ)` 跳过整个未来块，`keys≤rows` 处理保留下来的对角线区域。`keys<S` 同时限制 K/V 的有效加载；无效分数设为负无穷，使其指数权重为 0。S 非整块时，最后一个 query program 的多余行只参与内部计算，写回由 `rows<S` 关闭。

官方实现进一步把完全过去的区域和对角线区域拆成不同循环范围，让过去块省去逐元素因果判断。这是利用有效 key 集合简化工作量；块内布局、矩阵指令和搬运流水则由编译器继续安排。[FlashAttention 论文](https://arxiv.org/abs/2205.14135)把分块、在线统计和减少 HBM 中间访问组织为完整算法。

相应的优化位置也很具体：S² 矩阵仍被写出时，先检查算法如何保存中间结果；p 的交接昂贵时，检查两次 dot 的布局关系；矩阵单元等待输入时，检查搬运流水；增大 BQ 后变慢时，同时观察累加器、shared 和 program 数量。

## 6. 同一工作负载下的存储与耗时

实验还提供三个独立 kernel：QK 把 FP32 分数写到全局矩阵，按行 Softmax 写出 FP16 概率矩阵，最后做 PV。两块中间存储共 `6S²` 字节，单次写出再读取对应 `12S²` 字节的逻辑访问；缓存和重复加载会改变实际设备流量。

测量输入为 `S=1024、D=64`、非因果、连续 FP16，输出 FP32；设备 RTX 4060 Laptop，Triton 3.8.0。先编译、数值核对和预热，使用 CUDA Graph 测设备序列，四种方案交替顺序测六轮，每次约 40 ms，复用输入。分配和首次编译在计时之外。[原始结果](../../../../../examples/triton/results/attention_pipeline/report.json)与各配置完整 IR/PTX 一同保存。

| 实现 | 额外全局中间存储 | shared/CTA | 寄存器/线程 | 六轮耗时中位数 | 六轮范围 |
|---|---:|---:|---:|---:|---:|
| 三个 kernel | 6 MiB | 各 kernel 分别使用 | 各 kernel 分别使用 | 40.84 μs | 39.91–42.54 μs |
| 在线 BQ16/BK32 | 0 | 19456 B | 60 | 30.93 μs | 30.11–32.46 μs |
| 在线 BQ32/BK32 | 0 | 22528 B | 80 | 29.85 μs | 28.76–30.58 μs |
| 在线 BQ16/BK64 | 0 | 36864 B | 64 | 30.68 μs | 30.19–31.84 μs |

这组输入上，在线实现减少两块全局中间存储，执行时间也更短。BK 从 32 增至 64 虽减少循环次数，shared 却明显增加；驱动报告的潜在驻留 CTA 上限由 5 降至 2。BQ 加倍则增加 query 复用和累加器占用。三种在线配置的轮次范围有重叠，继续选择配置需要更多尺寸和测量。

主正确性检查覆盖三配置各 42 组输入：S=1/7/33/65/128、D=32/64、因果/非因果、两组随机种子，另加入放大 Q/K 的两组测试。最大绝对误差约 `3.54e-4`，常规输入同时检查尾部哨兵。计时的四个实现另与 FP64 参考比较，最大绝对误差低于 `8.58e-5`。

## 7. 局部实验

使用[观察脚本](../../../../../examples/triton/attention_pipeline/observe.py)和[实验说明](../../../../../examples/triton/attention_pipeline/README.md)。从工作区根目录、已激活的 GPU Python 环境运行：

```bash
python blog/examples/triton/attention_pipeline/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

1. 对比 `q16_k32` 和 `q16_k64` 的 `prepared.mlir、allocated.mlir、kernel.ptx`。指出两条 dot 的哪一条增加了归约长度，再核对 K/V 缓冲、p 暂存和矩阵指令数量。
2. 在脚本副本中把因果路径的循环上界改为 `end=S`，保留逐元素 mask。先计算 S=65、BQ16、BK32 时五个 program 各处理几块 key，再以 `--configs q16_k32 --check --out ...` 核对数值；结果写到实验目录的 `runs/` 下。
3. 纯思考：如果调用者还要求返回完整的归一化注意力权重 P，当前一次 key 扫描保存的 m/l/acc 是否足够在每块处理完时就写出最终 P？怎样安排重新计算或额外存储？

## 8. 实现范围与后续

当前实验为单头前向、无 dropout 的普通指针实现。每个有效 query 至少有一个有效 key；全掩码行、不同 Q/K 长度、反向和低精度格式需要补充相应契约。三 kernel 与在线版本的 FP16 转换位置不同，均按容差对照参考。计时比较同时包含算法、存储和 kernel 组织的变化，具体收益随输入与目标变化。

IR 中 FP16 dot 携带的 `inputPrecision=tf32` 属性属于通用文本形式，实际矩阵指令的输入类型在 PTX 中为 `f16.f16`。主例资源表使用 D=32，计时资源表使用 D=64；现代架构的描述符、warp 分工和异步矩阵指令在后端专题继续展开。
