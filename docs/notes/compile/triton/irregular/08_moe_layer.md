---
order: 80
title: 完整 MoE 层的实现与性能归因
---

# 完整 MoE 层的实现与性能归因

前面已经建立了两套联系：模型把每个 token 交给若干专家，执行器把这些选择变成排列、矩阵任务和输出归并。现在把它们接成一层可调用的 MoE，并比较两种实现：先把 token 打包成连续矩阵，或让第一投影直接读取原 token。

这次比较要回答一个完整的问题：省掉打包后，路由、矩阵计算和合并的总时间怎样变化？答案需要同时看被删除的工作，以及接收这项工作的消费者付出了什么成本。

![单 GPU MoE 的数据与计算交接](../images/moe_layer.svg)

## 1. 从模型公式确定执行契约

### 1.1 每个选择对应一次专家计算

输入 `X:[T,D]`，E 个专家共享中间宽度 F。路由器计算 `logits=XW_r+b_r`，为每行选 k 个不同专家，并在选中的 logits 上做 softmax。输出为：

$$
Y_t=\sum_{s=0}^{k-1}\alpha_{t,s}
\left[\operatorname{SiLU}(X_tW^g_{e_{t,s}})
\odot (X_tW^u_{e_{t,s}})\right]W^d_{e_{t,s}}.
$$

每个 assignment 有独立的专家编号和权重。即使两个 assignment 来自同一个 token，它们也可能读取不同的专家参数。专家计算可以按任意顺序完成，合并必须恢复 token、slot 和权重的对应关系。

所有路由选择都被保留，因此 assignment 总数始终是 `A=T*k`。专家行数 M_e 随输入变化，满足 `sum(M_e)=A`。这一关系允许宿主预留确定大小的中间存储，再让 GPU 动态填写专家区间。

### 1.2 把两次输入投影合成一次矩阵乘

Gate 和 Up 都读取同一个 X_e，可以把权重沿输出列拼接：

$$
W^{gu}_e=[W^g_e\ W^u_e],\qquad
H_e=X_eW^{gu}_e=[G_e\ U_e].
$$

于是每个专家执行两个 GEMM：`[M_e,D]@[D,2F]` 和 `[M_e,F]@[F,D]`。中间激活计算 `Z=SiLU(G)*U`。第一次投影的列坐标决定写入 G 还是 U；这项拼接在准备权重时完成。

两个 GEMM 的主要运算量合计为 `6*T*k*D*F` FLOPs。它说明总数学工作量，却没有表达专家行数分布带来的尾块、并行度和权重复用。第六章的任务数与填充比例提供了下一层估计。

### 1.3 明确中间结果的精度

本实现采用以下数值路径：

| 位置 | 计算与保存方式 |
|---|---|
| 路由 | X 转为 FP32，与 FP32 路由权重计算；选中概率保留 FP32 |
| Gate/Up GEMM | FP16 输入和权重，FP32 累加，H 保存 FP16 |
| SwiGLU | H 转 FP32 计算 SiLU 和乘法，Z 保存 FP16 |
| Down GEMM | FP16 输入和权重，FP32 累加，专家输出保存 FP16 |
| 合并 | 专家输出与路由概率转入 FP32 累加，Y 保存 FP16 |

每次保存 FP16 都引入一次舍入。验证使用两个参考：一个在相同位置执行 FP16 转换，用来检查实现；另一个保留 FP32 专家中间值，用来观察所选精度路径的整体误差。后续若把激活融入 GEMM 尾部，需要重新说明 H 的舍入是否保留，再据此比较数值。

## 2. 执行器怎样串起各个 Kernel

### 2.1 动态分组与静态存储

固定 T、D、F、E、k 后，主要缓冲区如下：

| 缓冲区 | 形状 | 内容与消费者 |
|---|---|---|
| ids、weights | `[T,k]` | 原 token 的专家选择和合并权重 |
| offsets | `[E+1]` | 每个专家在 packed 行空间的起止位置 |
| P、inverse | `[A]` | packed 行与原 assignment 编号的双向映射 |
| packed | `[A,D]` | 第一投影的连续输入，可由直接读取路径替代 |
| H | `[A,2F]` | Gate/Up 投影，供激活读取 |
| Z | `[A,F]` | 激活结果，供 Down 读取 |
| expert_out | `[A,D]` | 专家结果，供最终合并读取 |

以 T=256、k=2、D=128、F=256 为例，H、Z、expert_out 分别占 512、256、128 KiB；packed 另占 128 KiB。公共实验外壳为两条路径都预留 packed，因此本次对照测量访问路径的改变。实现专用的直接读取执行器时，还可以去掉这块预留空间。

这里的 offsets 存在 GPU 上。Grouped GEMM 读取它并计算任务范围，CPU 无须把 M_e 取回再逐专家启动计算。当前计数实现仍沿用第四章的逐专家扫描；当 E 增大时，可以把计数模块替换为分块直方图，而保持下游 offsets/P/inverse 的契约。

### 2.2 完整调用顺序

[MoELayer](../../../../../examples/triton/irregular/layer.py)的主要调用体如下：

```python
def __call__(self, x, indirect=False):
    if self.t == 0:
        return self.state.output
    self.routing(x)                         # logits、top-k、概率
    self.state.metadata(self.ids)           # counts、offsets、P、inverse
    if not indirect:
        self.state.pack(x)
    self.projection(x, indirect)             # H = [Gate, Up]
    activate(self.h, self.z)                 # Z = SiLU(Gate) * Up
    self.down_projection()                  # expert_out
    return self.state.combine(self.expert_out, self.weights)
```

这些操作按同一 CUDA stream 提交。分发完成后，第一投影才能读取它写出的 P 和 offsets；第一投影结束后，激活读取 H。每个 kernel 内部的线程同步由各自算法及编译器处理，kernel 之间则按 stream 的执行顺序交接。

路由部分使用 PyTorch 的矩阵乘、top-k 和 softmax；分发、Grouped GEMM、激活和合并使用本专题的 Triton kernel。宿主负责选择和连接这些组件，Triton 分别编译每个 kernel 的块程序。

该对象复用预分配输出，连续调用会更新同一块 Y 存储。调用方需要保留上次结果时使用 `.clone()`。这也是测试同时比较 packed、indirect 两条路径时先复制结果的原因。

### 2.3 CUDA Graph 如何容纳变化的路由

CUDA Graph 固定的是已经捕获的调用结构、地址和参数。ids、offsets、P 是这些调用在运行时写入的数组；Grouped GEMM 的循环读取它们的当前内容。只要总缓冲区容量和捕获条件仍成立，专家行数就可以随输入改变。

实测先捕获 T=33、k=2 的执行，再在原地址把 X 改成 `-X`。重放后，66 个路由槽的专家编号全部改变，输出仍与重新计算的分阶段参考一致，最大绝对误差为 `0.000732421875`。这验证了捕获的执行会重新路由和计算。

## 3. 直接读取能省什么，又增加什么

显式 packed 路径需要把每个 assignment 的输入行复制一次，再由 GEMM 读取。直接读取路径在第一投影中执行：

```python
q = tl.load(P + packed_row, valid_row, other=0)
token = q // TOPK
a = tl.load(X + token[:, None] * D + d[None, :], mask, other=0)
```

它保留 D 方向的连续访问，并把行定位移入消费者。两种第一投影的[实际 TTGIR](../../../../../examples/triton/results/irregular/layer/indirect_projection/kernel.ttgir)和[PTX](../../../../../examples/triton/results/irregular/layer/indirect_projection/kernel.ptx)保存在实验结果中，可与[packed 版本](../../../../../examples/triton/results/irregular/layer/packed_projection/kernel.ttgir)比较。

两份已保存的 SASS 都保留 `LDGSTS.E.64`、`LDSM` 和 `HMMA`：全局数据异步进入 shared，再转成矩阵片段参与计算。[Packed SASS](../../../../../examples/triton/results/irregular/layer/packed_projection/kernel.sass.txt) · [Indirect SASS](../../../../../examples/triton/results/irregular/layer/indirect_projection/kernel.sass.txt)。直接读取增加行索引依赖，但同一行的连续列仍能形成宽加载；第五章的“地址规则性”与第六章的矩阵供数在这里同时起作用。

本配置第一次投影的输出宽度为 `2F=512`，BN=32，因此每个 M tile 对应 16 个 N tile。直接读取版本在这些任务中重复取 P 并恢复 token 行。原 X 在 T=16 时为 4 KiB，在 T=1024 时为 256 KiB；连续打包和间接行读取的缓存复用条件也随之变化。现有产物可以确认索引工作与指令路径，缓存命中情况仍需要硬件计数来判断。

按一次完整的逻辑张量访问估计，删除 packed 的一次写入和一次读取对应 `2*A*D*sizeof(dtype)` 字节。T=256 的例子为 256 KiB。与此同时，原 X 的行仍要供给 GEMM；相同输入 tile 被多个输出列 tile 使用时，还会重复进行行定位与读取。缓存、指令数量和任务次序共同影响实际成本。

可以把两种整层时间写为：

$$
T_{packed}=T_{common}+T_{pack}+T_{proj,p},\qquad
T_{indirect}=T'_{common}+T_{proj,i}.
$$

若其他阶段成本接近，则直接读取获益的条件是 `T_proj,i - T_proj,p < T_pack`。其中 common 包括路由、分组元数据、激活、Down 与合并。完整执行还会改变阶段之间的缓存状态，所以最后必须比较整层，而不是只把分项时间相加。

## 4. 正确性与整层测量

### 4.1 先改变结构，再比较数值

[检查脚本](../../../../../examples/triton/irregular/observe_layer.py)包含空输入、单 token、k=3、非整齐 D/F 和普通批次。四组指定输入中，packed 与 indirect 输出逐元素相同；与相同舍入位置的参考相比，最大绝对误差为 `0.00048828125`；与 FP32 专家参考相比为 `0.0011208653`。另有上一节的变化输入 CUDA Graph 检查。

这几类输入分别检查总容量、空专家、路由映射和 GEMM 尾部。整数排列不变量在第四章单独检查；整层测试进一步确认它们与实际专家结果、概率和输出交接一致。

### 4.2 对比范围

测量固定 D=128、F=256、E=8、k=2，FP16 专家权重，tile=`16×32×32`、24 个 worker。设备为 RTX 4060 Laptop，Triton 3.8.0。预热后执行六轮交替顺序计时；每次 CUDA Graph 包含八次整层调用，每轮重放二十次。

这组 tile 保持较小的 M/N 尾块，作为不同路由输入的共同对照配置。第六章使用固定的每专家 64 行，单独比较 `32×64×32` 与 worker 数；那组局部最优配置需要重新放进完整层验证。整层包含两种 GEMM 形状、动态 M_e 和其他 kernel，调优目标也随之改变。

计时覆盖路由输入的 FP32 转换、router/top-k/softmax、计数/前缀/排列、可选 pack、两次专家投影、激活和合并。缓冲区与权重已准备，JIT 和 Graph 捕获在计时前完成。输入与工作集反复复用，因此结果对应这种缓存和设备执行条件，服务入口的 CPU 请求处理另行测量。

| T 与路由 | Packed 中位数 µs | Indirect 中位数 µs |
|---|---:|---:|
| 16，普通随机输入 | 31.00 | 29.75 |
| 256，普通随机输入 | 64.59 | 65.88 |
| 256，集中到两个专家 | 60.14 | 61.21 |
| 1024，普通随机输入 | 178.30 | 187.61 |

T=256 的普通输入得到专家行数 `[64,66,70,50,70,54,66,72]`；偏斜对照在前两个专家的路由 logits 上加 10，得到 `[256,256,0,0,0,0,0,0]`。这样可以受控改变任务分布，不涉及重新训练模型。

### 4.3 用分项时间解释一个具体选择

另把各阶段独立捕获和交替计时。T=256 普通输入的中位数如下：

| 阶段 | 时间 µs |
|---|---:|
| Router、top-k、softmax 及输入转换 | 16.77 |
| 计数、前缀、排列 | 4.17 |
| Pack | 1.47 |
| Gate/Up：packed 输入 | 27.21 |
| Gate/Up：直接读取 | 29.93 |
| 激活 | 1.70 |
| Down | 14.94 |
| 合并 | 1.47 |

直接读取删去了约 1.47 µs 的 pack，但这组分项测量中第一投影增加约 2.72 µs；整层也呈现 packed 略快。T=16 时路由与启动占比较大，删除一次独立 pack 在本次整层测量中有收益。不同 T 应分别选择候选，再复测收益是否稳定。[每轮数据与完整报告](../../../../../examples/triton/results/irregular/layer/report.json)

偏斜输入在本次单卡实验中更快：同样数量的 assignment 聚集成两个大组，行尾浪费更少，活跃权重集合也更小。这些是可继续验证的解释，当前记录尚未采集缓存硬件计数。分布式专家并行还要考虑 token 集中到少数设备后的通信和设备负载，单卡的这一结果不能直接用于选择训练路由策略。

T=1024 的分项对照更明显：第一投影从 94.74 µs 增至 105.48 µs，增加约 10.75 µs，而 pack 为 2.46 µs。它支持保留打包这一配置选择；进一步区分重复索引、缓存和调度的贡献，需要分别改变 N tile 数、访问顺序并采集计数。

### 4.4 Router 的 FLOPs 为什么解释不了耗时

路由矩阵乘约有 `2TDE` FLOPs，专家三次投影约有 `6TkDF` FLOPs，二者比值为：

$$
\frac{2TDE}{6TkDF}=\frac{E}{3kF}
=\frac{8}{3\times2\times256}\approx0.52\%.
$$

但路由阶段还包括输入转换、bias、top-k 与 softmax，它们要读写数据、做选择或归约，并提交设备工作。小矩阵也很难像大 GEMM 一样摊薄启动成本。代码中的这五类框架操作需要结合 profiler 才能确定实际 kernel 数。

T=16 的独立路由阶段为 11.89 µs，完整 packed 层为 31.00 µs；T=256 分别为 16.77 与 64.59 µs。两组比例约为 38% 和 26%，提示小批次应优先检查路由和启动。分项与整层采用独立捕获，比例用于判断优化方向，精确的时间分摊应在完整调用时间线上读取。

可能的改进是融合路由后处理、减少临时写出、用适合小 E 的选择算法，再结合 CUDA Graph 降低宿主提交成本。它们需要保持所选专家和权重的语义；下一章会看到，现代路由还会把用于选择的分数与用于加权的分数分开。

## 5. 两项局部实践

### 5.1 恢复 token 的合并结果

在 [exercises.py](../../../../../examples/triton/irregular/exercises.py)完成 `combine_assignments`。输入为 packed 专家结果 `z:[T*k,D]`、`inverse:[T*k]` 和权重 `weights:[T,k]`，返回 `[T,D]`，用 weights 的 dtype 累加。支持空 T，保持每个 token 的 k 份结果与原 slot 权重配对。

从 blog 根目录、已激活实验 Python 环境运行：

```bash
python examples/triton/irregular/check_exercises.py --part 1
```

检查包括改变一个 packed assignment 后，只有所属 token 的输出发生相应变化。

### 5.2 分配任务，再比较一个配置

完成同文件的 `worker_tasks`，返回指定 worker 在固定步长分工下的全部任务。检查覆盖、唯一归属以及 worker 多于任务的情况：

```bash
python examples/triton/irregular/check_exercises.py --part 2
```

随后在 [observe_grouped.py](../../../../../examples/triton/irregular/observe_grouped.py)所在目录创建一份脚本副本，保留输入与数值检查，只改变 BM 或 worker 数中的一项；使用 `--output` 把新结果放到自己的 `runs` 子目录。先用第六章的任务数、填充比例与并行工作量作预测，再记录数值、每轮时间及生成代码。保留一个没有改善的配置，并解释下一次该检查哪一项成本。

## 6. 从这一层继续深入

本专题已经把模型选择、索引语义、数据重排、任务分配和编译器生成连接起来。进一步研究时，可以固定同一 MoE 公式，分别替换计数器、第一投影输入路径或尾部融合，沿同一正确性契约比较收益。

本次执行器覆盖单 GPU 前向推理。训练需要把第二章的梯度关系实现为反向 kernel；专家并行需要在分发与合并处加入设备间通信；块稀疏完整实现则需要接通第七章的 SDD 与 DSD 两段。它们都可以复用这里的 assignment 编号和输出对应关系，同时增加自己的存储、通信及性能分析。

接下来分别学习[现代 MoE 的专家结构与路由](./09_modern_moe.md)和[专家并行的数据交换](./10_expert_parallelism.md)：前者改变专家如何组成一层，后者把这里的分发与合并扩展到多个进程和设备。
