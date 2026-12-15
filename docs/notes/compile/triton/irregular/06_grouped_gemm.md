---
order: 60
title: Grouped GEMM 与专家负载调度
---

# Grouped GEMM 与专家负载调度

分发完成后，专家 e 拿到 `A_e:[M_e,K]`，使用自己的权重 `W_e:[K,N]` 计算 `C_e`。不同专家的 M_e 由路由决定。逐专家提交矩阵乘很直接，但一批小矩阵会产生多次启动，每次也只有有限的 tile 可以占用 GPU。

Grouped GEMM 把这些矩阵乘的输出 tile 放进统一任务空间。一个 kernel 根据任务号找到专家、行块和列块，再执行常规矩阵乘。优化涉及两层：外层怎样分配一批不规则任务，内层怎样让一个 tile 使用连续访存、片上复用和矩阵指令。

## 1. 统一任务空间

### 1.1 从输出 tile 定义任务

设每个输出 tile 为 `BM×BN`。专家 e 的任务数为：

$$
Q_e=\lceil M_e/BM\rceil\lceil N/BN\rceil,\qquad
Q=\sum_e Q_e.
$$

按专家建立任务前缀 `task_begin[e]`，任务 q 所属专家满足：

$$
task\_begin[e]\le q<task\_begin[e+1].
$$

局部编号 `l=q-task_begin[e]`。若先沿输出列走，则：

```text
tile_m = l // ceil(N/BN)
tile_n = l %  ceil(N/BN)
```

专家行前缀 offset 与任务前缀承担不同工作。offset 定位 packed 数据的起点；task_begin 定位这组矩阵的 tile 编号。改变 BM、BN 会改变任务前缀，同时保持原数据行前缀。

### 1.2 空专家与尾块

取 M=`[0,3,17]`、N=45、BM=16、BN=32：

| 专家 | 行区间 | 行 tile ×列 tile | 任务区间 |
|---|---|---|---|
| 0 | `[0,0)` | 0×2 | `[0,0)` |
| 1 | `[0,3)` | 1×2 | `[0,2)` |
| 2 | `[3,20)` | 2×2 | `[2,6)` |

任务 4 属于专家 2，局部编号 2，对应行块 1、列块 0。它覆盖本专家的行 16–31、列 0–31，其中只有行 16 有效。读取 packed 时加上行起点 3，因此有效输入行是全局 packed 行 19。

边界判断使用本专家的 M_e。若只判断 `global_row < 所有专家总行数`，较早专家的尾块就可能读到下一专家的数据，形成跨组错误。

## 2. 静态 Persistent 分工

### 2.1 一个 worker 接一串任务

启动 P 个 program，worker p 依次执行：

$$
q=p,\ p+P,\ p+2P,\ldots <Q.
$$

每个合法 q 都有唯一余数 `q mod P`，因此恰好属于一个 worker。这个简单的覆盖证明与任务大小无关；大小影响的是负载是否均衡。

若 Q=6、P=4，四个 worker 的任务分别是 `[0,4]`、`[1,5]`、`[2]`、`[3]`。增加 P 可以让更多任务同时参与调度，也会改变驻留资源与每个 worker 的工作量。P 通常结合设备和输入选择，不必等于 SM 数。

### 2.2 在设备上扫描专家边界

固定版本 Triton [官方 Group GEMM](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/08-grouped-gemm.py#L107)采用设备端组遍历与固定步长任务分配。配套实现沿用这个结构，将专家数据保存为共享 packed 矩阵与权重数组，并补齐三轴边界：

```python
task = tl.program_id(0)
begin = 0
for e in range(E):
    first = tl.load(Offsets + e)
    last = tl.load(Offsets + e + 1)
    m = last - first
    tasks = tl.cdiv(m, BM) * tl.cdiv(N, BN)
    end = begin + tasks
    while (task >= begin) & (task < end):
        local = task - begin
        tile_m = local // tl.cdiv(N, BN)
        tile_n = local % tl.cdiv(N, BN)
        # 此处计算并写回一个输出 tile
        task += WORKERS
    begin = end
```

worker 的 task 单调增加，专家区间也按编号递增。当前 task 超出本组区间后，继续扫描下一组即可。空专家的 begin=end，循环体自然跳过。

这种实现让 CPU 无须读回每组计数再决定每个 kernel 的网格。代价是每个 worker 都要读取并遍历组元数据。专家数很多时，可以另建任务表、二分定位组，或使用其他任务分发方式；这些方案会增加元数据生成、访存或同步。

### 2.3 任务边界的三种表示

统一任务空间可以采用不同的元数据组织。选择取决于元数据的生成成本、重复使用次数和尾部浪费：

| 组织方式 | 怎样定位工作 | 主要取舍 |
|---|---|---|
| 连续 packed 行＋专家区间扫描 | worker 扫描 offsets，在本专家区间内执行多个 tile | 元数据紧凑；每个 worker 都要扫描组 |
| 对齐后的 assignment 表＋行块专家表 | 行块编号查 expert_ids，再从 sorted_token_ids 取每行 assignment | 增加排列和填充；消费者可以直接查表定位专家 |
| BSR 行指针＋块列号 | 输出块行通过 row_ptr 遍历存在的 K 块 | 显式跳过空块；每个输出任务的循环长度可能不同 |

第二种可见于固定版本 [vLLM v0.8.5 的 moe_align_block_size](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)：先计数，再把各专家行数向 BM 对齐，填写 sorted_token_ids 和每个行块的 expert_ids。消费者从 assignment 编号除以 top-k 恢复 token 行，填充项由有效性判断屏蔽。其 N 方向仍继续切 tile；行块专家表负责解决的是任务归属。

第一种是配套 kernel 的实现，第二种把定位工作提前到分发阶段，第三种会在下一章展开。比较方案时，要把元数据生成与消费者放在一起测量。若一张表被多个投影复用，准备成本可以摊薄；路由每次变化时，就需要重新生成相应表。

## 3. 一个任务怎样执行矩阵乘

### 3.1 输入、累加与输出归属

任务确定后，输出行列为：

```python
rm = tile_m * BM + tl.arange(0, BM)
rn = tile_n * BN + tl.arange(0, BN)
acc = tl.zeros((BM, BN), tl.float32)
for block in range(tl.cdiv(K, BK)):
    rk = block * BK + tl.arange(0, BK)
    av = tl.load(A + (first + rm[:, None]) * K + rk[None, :],
                 (rm[:, None] < m) & (rk[None, :] < K), other=0)
    bv = tl.load(W + e * K * N + rk[:, None] * N + rn[None, :],
                 (rk[:, None] < K) & (rn[None, :] < N), other=0)
    acc += tl.dot(av, bv)
tl.store(C + (first + rm[:, None]) * N + rn[None, :], acc,
         (rm[:, None] < m) & (rn[None, :] < N))
```

输入尾部填零，使补出来的乘积不改变有效位置的和；输出只写有效坐标。每个任务拥有独立的输出 tile，K 循环的部分和由该 program 持有，因此不同任务之间无需原子累加。下一任务开始时重新建立全零 acc。

本专题的 group 内部共享 K、N，M_e 动态变化。通用 Group GEMM 还可以让各组拥有不同 K、N 和 stride；额外的元数据会进入每组地址计算与循环次数。

配套实现的计数、排列及多项偏移使用 int32。输入契约要求专家编号落在 `[0,E)`、offsets 单调且末项等于总 assignment 数，任务计数及带尾块的元素偏移都落在有符号 32 位范围。扩大规模时，应先检查 `E*K*N`、输出偏移、任务前缀等乘积，再把相关地址算术整体提升到 int64。只把最终指针转宽，无法修复已经溢出的中间整数。

分发中的 `tl.load(IDs + q, q < A, other=0)` 为无效 q 提供合法专家号 0，随后读取 `Offsets[0]`；有效输入仍由调用方保证编号合法。GEMM 的间接读取也用 q=0 作为尾部占位，真正的数据读取与输出写回继续受有效行 mask 约束。占位值让地址计算有定义，mask 决定哪些元素参与结果。

### 3.2 任务循环与编译器生成的矩阵实现

M=`[0,3,17]`、K=37、N=45 的[真实 TTIR](../../../../../examples/triton/results/irregular/grouped/tail_kernel/kernel.ttir)保留了三层结构：外层 `scf.for` 扫描专家，中间 `scf.while` 领取本 worker 的任务，内层 `scf.for` 完成两次 BK=32 的点积。

TTGIR 为内部 `dot` 选择了：

```mlir
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0,
                       warpsPerCTA = [1, 4], instrShape = [16, 8]}>
```

输入经过 `ttg.local_alloc` / `ttg.local_load` 进入 dot operand 布局。实际 PTX 包含 `ldmatrix.sync.aligned.m8n8.x4` 和 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`，SASS 中可看到 LDSM/HMMA。[完整产物](../../../../../examples/triton/results/irregular/grouped/tail_kernel/kernel.ttgir) · [PTX](../../../../../examples/triton/results/irregular/grouped/tail_kernel/kernel.ptx) · [SASS](../../../../../examples/triton/results/irregular/grouped/tail_kernel/kernel.sass.txt)

外层 grouped 任务空间由 kernel 作者定义；编译器继续对内部块值选择布局、矩阵指令和存储实现。修改 M_e 的值会影响运行时任务数；修改 BM/BN 等编译常量则会产生新的编译特化。

## 4. 负载均衡与数据复用的取舍

### 4.1 任务数与任务代价

固定步长分配均匀地分摊任务数量。本例各专家共享 K，每个完整 tile 的主要计算量相近，已经提供了一个可用的近似。如果各组 K 不同，某个 worker 分到的 tile 可能都更长；即使任务数相等，完成时间也不同。

动态队列可以让先完成的 worker 继续领取工作，代价是共享计数器、原子访问与不确定的执行顺序。另一种方式是估计任务成本后重新排列任务，保留静态编号。选择取决于成本差异、任务总量、队列竞争和局部性。

### 4.2 小专家的填充效率

对每个专家，行方向有效计算比例可近似写为：

$$
\eta_M=\frac{\sum_e M_e}{\sum_e\lceil M_e/BM\rceil BM}.
$$

这一比例刻画 tile 空位，尚未包括列和 K 的尾部、启动和访存。本章 `[0,3,17]`、BM=16 时为 `20/48≈41.7%`。缩小 BM 可以减少空位，但也会减少每个 tile 对权重的复用，并增加任务和元数据处理。

将同专家的相邻行块安排在较近时间执行，有机会复用 W；连续执行相邻列块，则可能复用 A。任务顺序与线程布局解决不同层面的局部性。前面 [GEMM 的 grouped tile 顺序](../scheduling/work_distribution.md)在一个矩阵内部重排 tile，本章则把多个矩阵加入同一个任务空间。

### 4.3 直接读取原 token，还是先打包

直接 gather 模式把输入行改为：

```python
q = tl.load(P + first + rm, rm < m, other=0)
source_row = q // TOPK
```

后面的 K 方向仍是连续访问，可以使用第五章的整行地址分析。它省去了独立 packed 矩阵的写入和读取；同一输入 tile 被多个 N tile 使用时，各任务会再次读取映射并访问原行。

显式 pack 则把这部分索引工作提前完成，GEMM 获得连续行区间，也便于多个后续计算复用。两种方式使用同一个 P 和任务分工，适合受控比较。当前 GPU 参考输入的两种结果逐元素相同；完整层的时间对照放到第八章。

## 5. 动态元数据与实测对照

测试包括 M=`[0,3,17]` 和 `[7,0,13]`。两组总行数、K、N 相同，只修改 offset 内容；生成的 PTX 哈希相同，运行时算出的专家区间和任务数发生变化。1、4、24 个 worker 分别与 FP32 参考矩阵乘比较；全部空组、单行、K/N/M 尾部和输出末端哨兵也通过检查。

性能对照另用八组 `64×128 @ 128×256`、FP16 输入输出、FP32 累加，Grouped tile 为 `32×64×32`。PyTorch 基线对八组分别调用 `torch.mm`，各版本均写入预分配输出。计时前元数据已经准备好。

在 RTX 4060 Laptop 上，预热后六轮交替顺序计时，每次 CUDA Graph 含 16 次同样的计算：

| 实现 | 六轮中位数 µs | 六轮范围 µs |
|---|---:|---:|
| 八次 `torch.mm` | 15.95 | 15.18–16.33 |
| Grouped，8 worker | 12.99 | 12.67–14.41 |
| Grouped，24 worker | 5.70 | 5.64–6.48 |
| Grouped，48 worker | 4.37 | 4.33–4.63 |

8 worker 只提供少量可调度 CTA；增加到 24、48 后，本次输入获得更多并行工作。八组进入同一 kernel 还减少了设备侧多次 kernel 启动。这里保持相同固定工作集并使用 CUDA Graph，数据没有逐轮换成冷输入；结果对应这一执行条件。路由、分发与合并会在整层测量中计入。

[数值、元数据与原始计时](../../../../../examples/triton/results/irregular/grouped/report.json) · [实验入口](../../../../../examples/triton/irregular/observe_grouped.py) · [kernel 实现](../../../../../examples/triton/irregular/grouped.py)

## 6. 理解与局部任务

任务表、持久 worker 与硬件驻留的关系，也可对照[GPU 任务分组与 Grouped GEMM](../../../hardware/gpu/device_scheduling/grouped_gemm.md)。

1. M=`[1,1,30]`、N=64、BM=16、BN=32，求三个专家的任务区间。q=5 属于哪一组、哪一个 tile？
2. 总 token 数固定，更多专家得到一两行输入时，缩小 BM 会改善哪些成本，又可能增加哪些成本？
3. 使用第八章的集中练习入口，把静态任务序列写为 `worker + step*workers`，核对每个合法任务恰好出现一次，再比较两种 worker 数。

接下来用[块稀疏表示](./07_block_sparse.md)从另一种角度组织专家计算，比较“许多小矩阵”与“一张带结构的稀疏矩阵”。
