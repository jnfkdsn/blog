---
description: 从查询行和键列算出循环边界，用 FP64、机器码和 Nsight Compute 验证尾块、全空行与跳过整块的效果。
keywords: Triton、因果掩码、BF16、HMMA、Nsight Compute
updated: 2026-12-26
pageClass: compact-tables
---

# 用 Triton 实现因果分块前向，核对实际矩阵指令

在[实验工程](../../../../../examples/labs/index.md#inference-kernels)的 `examples/inference-kernels` 目录运行 `python3 attention/forward.py` 可执行本节的设备实验。只用普通电脑时，`python3 attention/read.py` 可以核对下文实测的工作量。

[可运行的前向](../../../../../examples/inference-kernels/attention/kernels.py)接收连续的 Q、K、V。Q 的形状是 `[查询头, 行数, 宽度]`。K 和 V 的形状是 `[键值头, 长度, 宽度]`。除了输出和每行的 LSE，程序不在全局内存中另建分数矩阵。源码里的 `prefill`、`update` 和 `finish` 分别决定访问哪些块、怎样推进一行、最后写什么。

## 用最后一个查询位置限制循环

把行块编号记为 $t$，行高为 $r$，列宽为 $c$。查询局部行 $i$ 的实际位置是 $a+i$，只能看见 $j\le a+i$ 的键。键有 $L$ 个。块内最大的候选位置为 $a+(t+1)r-1$，所以列循环的排他上界可以取

$$
e_t=\min\{L,\max(0,a+(t+1)r)\}.
$$

实际执行 $\lceil e_t/c\rceil$ 次。末块不足 $r$ 行时，上界可能略宽，却不会漏掉任何合法键。进入边缘块后还要分别处理三件事。

- 行超出查询张量时，加载返回零，不写结果。
- 键列超出物理长度时，K、V 用带掩码的加载并补零。仅把分数设为负无穷，仍可能让非法地址被读到，或让无效的 V 通过 $0\times\mathrm{NaN}$ 污染结果。
- 键有存储，但对某一行在未来，必须在求最大值之前把该分数改为负无穷。补零键只会令点积为零，仍然参与竞争。

[前向测试](../../../../../examples/inference-kernels/attention/forward.py)刻意令 $a=-68$、查询 143 行、键只有 75 个。前 68 行全空，第一块连内层循环都不进入，第二块同时有空行和非空行。另一个测试令 65 行查询覆盖 193 个位置的结尾，六个查询头共享两个键值头。两组的 LSE 换回自然对数后，在非空行与 FP64 最大差均小于 $10^{-6}$。空行单独检查负无穷和零向量。

## 分数与输出为何都能交给矩阵单元

```python
score = tl.dot(q, tl.trans(k)) * scale2
m, den, num = update(tl.where(visible, score, -float("inf")), v, m, den, num)
```

`scale2` 表示已经包含换底的缩放。`update` 用 FP32 做行归约，在第二次 `tl.dot` 中把指数块转换成 BF16，与 V 相乘，旧分子先乘校正系数，作为累加器传进去。要从这几行推到硬件工作量，需知道矩阵指令的形状。

在 RTX 4060 Laptop 上，保存 64 行、64 列、头宽 64 的编译产物并用 `cuobjdump -sass` 检查。可以找到 `HMMA.16816.F32.BF16`。每条 warp 指令完成 $16\times8\times16$ 次乘加。一块有两次 $64^3$ 的乘加，共需 $2\times64^3/(16\times8\times16)=256$ 条这样的 warp 指令。四个 warp 执行相同的循环体，反汇编中有 64 处 HMMA。单看静态代码还不知道循环实际跑了几次。

## 线程块数相同，矩阵指令少了近一半

[测量输入](../../../../../examples/inference-kernels/attention/results/forward.json)是 8 个头，1024 行方形因果注意力。每头有 16 个查询块。完整扫描每块访问 16 列，跳过未来整块时，每头访问 $1+2+\cdots+16=136$ 个方格。两者仍然都启动 $8\times16=128$ 个 CTA。

[计数程序](../../../../../examples/inference-kernels/attention/observe.py)另开进程，在已经预热的相同地址上连续执行 16 次，用 Nsight Compute 的应用区间复放收集[计数](../../../../../examples/inference-kernels/attention/results/observe.json)。以下动态计数是整个区间的总数。

| 列循环 | 每次访问方格 | 16 次的 CTA | Tensor 管线指令 | 独立计时每次 |
|---|---:|---:|---:|---:|
| 扫描全部 | 2048 | 2048 | 8388608 | 173.46 µs |
| 跳过整块 | 1088 | 2048 | 4456448 | 106.13 µs |

后一个计数恰好等于 $1088\times256\times16$。同一层的全局加载扇区从 17301504 降至 9437184，写入扇区都是 540672。Q、输出和 LSE 的规模没有变。两个版本在同一输入上的输出和 LSE 逐项相同。

时间来自无采集器的 CUDA 图重复调用，11 组取中位数。对照的显式分数实现把中间矩阵留在全局存储，计时约 899 µs，它还改变了中间精度和提交次数，不能用来单独估计一次全局写回的代价。进一步把行块改成 32，寄存器由每线程 154 降至 94，跳块版本反而要 151.70 µs。查询块加倍，更多块要重复读取同一批 K、V。

## 行块缩小后，四个 warp 的分工也变了

[64 行 TTGIR](../../../../../examples/inference-kernels/attention/results/prefill-64.ttgir) 与 [32 行 TTGIR](../../../../../examples/inference-kernels/attention/results/prefill-32.ttgir) 都来自上面的因果跳块版本。不要只搜索第一个 `warpsPerCTA`。在 32 行文件的开头，普通的 `#blocked` 布局也写着 `[4, 1]`。找到计算分数的 `tt.dot`，沿结果类型或操作数里的 `parent = #mma` 回到文件开头，看 `#ttg.nvidia_mma` 的定义。

64 行版本的矩阵布局写着 `warpsPerCTA = [4, 1]`。四个 warp 沿行分工，同一行的最大值和指数和都能在一个 warp 内求出。

32 行版本改成了 `[1, 4]`。同一行的分数分散在四个 warp 中，行归约需要交换数据。第二次矩阵乘法中，四个 warp 各算一部分输出列，每一部分又都要用到这一行的完整权重。沿第二个 `tt.dot` 的左操作数往前找，能看到权重经过 `ttg.local_alloc` 暂存在共享内存中，再按新布局读出。

[64 行机器码节选](../../../../../examples/inference-kernels/attention/results/prefill-64.sass.txt)和 [32 行机器码节选](../../../../../examples/inference-kernels/attention/results/prefill-32.sass.txt)保留了所有 HMMA 和块同步指令的偏移。行数减半，每次循环里的矩阵工作也减半，静态 HMMA 从 64 处减到 32 处。`BAR.SYNC.DEFER` 却分别出现在 6 和 13 个静态位置。循环里的同一处可以执行多次，不能按这两个数相减估计多等了多少周期。缩小行块同时改变了读取次数和块内协作，仅凭这一对计时也无法拆出两者各自的代价。[第 5 章的驻留估算](../gpu/residency.md)只能回答能放下多少块，还要看每块到底做了多少工作。

复现时先把 `TRITON_CACHE_DIR` 指向空目录，再运行 `attention/forward.py`。用 `runs/prefill-32-True.cubin` 的内容逐字节匹配缓存中的 `prefill.cubin`，取同目录的 `prefill.ttgir`，用 `cuobjdump -sass` 反汇编。两个版本的[输入、编译配置与二进制摘要](../../../../../examples/inference-kernels/attention/results/compilation.json)都随包提供。编译器变动后可以重复这套核对，布局和指令数也可能跟着变。
