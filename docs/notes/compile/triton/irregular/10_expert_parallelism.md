---
order: 100
title: 专家并行：Token 交换、负载与通信计算重叠
---

# 专家并行：Token 交换、负载与通信计算重叠

MoE 可以让每个 token 只激活少量专家，但全部专家的权重仍需要存储。专家并行（Expert Parallelism，EP）把不同专家放到不同设备上，让这些设备共同完成一层。由此产生新的交接：token 起初所在的设备，可能没有它选中的专家；专家算完以后，结果还要返回原 token 的位置。

EP 的主线可以沿一次 assignment 走完：路由选中专家 → 找到专家所在设备 → 分发输入 → 在目的设备按专家计算 → 返回结果 → 恢复 token 并加权合并。正确性依赖身份和次序，性能依赖数据量、目的地分布、设备负载与通信重叠。这一章把单卡的 P/inverse 扩展到这条完整路径。

## 1. 专家怎样分布到设备

### 1.1 专家拥有者与 token 来源

先采用最直接的放置：E 个专家均匀分给 P 个进程，每个进程控制一台设备。`owner(e)` 返回专家 e 所在的 rank。rank 是进程在通信组中的编号。

每个 rank r 起初拥有 $T_r$ 行输入。路由选择的完整身份是 `(r,t,s)`：r 是来源进程，t 是该进程内的 token 行，s 是 top-k 的槽位。单卡编号 `q=t*k+s` 继续有效，但不同 rank 的 q 可以相同，跨设备时需要保留来源。

专家设备收到输入以后，只要选对参数、保留返回关系，就可以重新排列这些行以获得较大的 GEMM。恢复输出时，必须让每份结果与原 `(r,t,s)` 的权重重新配对。

### 1.2 EP 与其他并行维度

| 方式 | 参数怎样分布 | 主要交接 |
|---|---|---|
| 数据并行 DP | 同一模型或同一参数分片组有多个副本 | 不同样本的计算；训练时汇总相应梯度 |
| 张量并行 TP | 同一个专家/矩阵的维度分到多设备 | 局部矩阵结果的收集或归约 |
| 专家并行 EP | 不同专家分给不同设备 | token 发往专家，再返回并合并 |
| 流水并行 PP | 不同层放在不同设备组 | 层间激活和反向梯度 |

一个专家也可以由 TP 子组共同执行；此时 `owner(e)` 指向一个组，再由组内协议处理矩阵分片。EP 增大后，单设备的专家权重通常减少，但每个 token 触及的远端目的地可能增加。选择并行规模，需要同时计算参数容量和通信代价。

## 2. Dispatch：从来源顺序变成目的地顺序

### 2.1 先确定每对进程交换多少行

令 $C_{r,d}$ 为来源 r 发往目的 d 的 assignment 数。矩阵 C 的第 r 行是 r 的发送计数，第 d 列是 d 的接收计数，满足：

$$
\sum_d C_{r,d}=T_rk,\qquad
M_d=\sum_r C_{r,d},\qquad
\sum_dM_d=k\sum_rT_r.
$$

先按目的 rank 对本地 assignment 稳定排序，形成发送排列 P_r。随后把输入行 `X[P_r//k]` 打包，按 C 的行拆成 P 段。目的 d 从每个来源取对应段，再按来源顺序拼接。

这就是变长 All-to-All 的逻辑。每个来源向每个目的地发送不同一段数据，各段长度可以不同。实现既可以用集合通信接口，也可以采用专门的点对点或设备通信 kernel；上面的身份和计数契约保持一致。

### 2.2 一份实际计数矩阵

配套实验使用四个 CPU 进程、八个专家，每个 rank 持有连续两个专家。输入行数为 `[3,2,0,4]`，k=2。实际混合路由得到：

| 来源 → 目的 | rank 0 | rank 1 | rank 2 | rank 3 | 发送行数 |
|---|---:|---:|---:|---:|---:|
| rank 0 | 1 | 2 | 2 | 1 | 6 |
| rank 1 | 1 | 1 | 1 | 1 | 4 |
| rank 2 | 0 | 0 | 0 | 0 | 0 |
| rank 3 | 2 | 2 | 2 | 2 | 8 |
| 接收行数 | 4 | 5 | 5 | 4 | 18 |

rank 2 没有本地 token，仍收到五行专家输入。因此它必须参加计数、分发和返回的所有通信。根据本地 T=0 提前退出，会使其他进程无法完成同一轮交接。

![EP 的发送排列、专家计算与逆向返回](../images/moe_ep.svg)

### 2.3 变长交换的接口

[实验中的 exchange](../../../../../examples/triton/irregular/expert_parallel.py)直接调用 PyTorch 集合通信：

```python
def exchange(tensor, send_counts, recv_counts):
    out = torch.empty((sum(recv_counts), *tensor.shape[1:]),
                      dtype=tensor.dtype)
    dist.all_to_all_single(
        out, tensor.contiguous(),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
    )
    return out
```

split sizes 指第一个维度的行数。对于 `[A,D]` 的输入，一行包含 D 个元素。所有进程先交换每个目的地的计数，准备接收空间，再以相同次序交换输入和身份元数据。两端对应的发送、接收长度必须一致。[PyTorch 2.14 接口](https://docs.pytorch.org/docs/2.14/distributed.html#torch.distributed.all_to_all_single)

本机 CPU 实验把元数据保存为 `(origin_rank,q,expert_id)` 三列。它清楚展示了数据去了哪里。优化实现可以把来源和 q 压缩到排列 handle 或前缀中，减少随每行携带的字节。

## 3. 专家计算与逆向返回

### 3.1 目的设备继续进行本地分组

接收顺序通常按来源分段，同一专家的行可能来自多个来源。目的设备按 expert_id 再做一次局部归组，交给 Grouped GEMM。这样有两层映射：来源到目的地的发送排列，以及目的地内部的专家排列。

最简单的返回方案把专家结果写回原接收槽位。若 GEMM 在重新排序后的连续缓冲区中产生结果，就先用本地 inverse 恢复接收顺序。此时每个来源对应的结果段，长度仍是原来的接收计数。

### 3.2 交换计数的方向反过来

返回时，原来的 recv_counts 变成 send_counts，原来的 send_counts 变成 recv_counts：

```python
returned = exchange(expert_output_in_receive_order,
                    recv_counts, send_counts)
assignment_result = torch.empty((T * k, D), dtype=returned.dtype)
assignment_result[send_permutation] = returned
y = (assignment_result.view(T, k, D)
     * weights[:, :, None]).sum(dim=1)
```

反向交换把结果带回原发送排列的顺序，最后一行写回 q 的位置。假设来源 rank 0 的发送排列以 `[3,0,5,...]` 开头，返回的前三行仍属于 q=3、0、5；`assignment_result[P]=returned` 恢复到 q=0、1、2……，随后按 token 与 slot 合并。

实验同时让身份元数据走一遍返回通信，断言返回后与发送前逐元素相同，再把数值与不通信的逐 token 参考比较。这样即使两位专家恰好输出相似值，排列错误也能独立暴露。

### 3.3 路由权重乘在哪里

上面先返回未加权专家结果，再在来源端乘权重。也可以把权重随输入发出，在专家设备上完成乘法，返回时只做求和。两者在实数代数下等价，低精度下要进一步约定乘法与舍入位置。

必须恰好乘一次。若专家端已经加权，来源端再次乘，就把 $\alpha f(x)$ 变成 $\alpha^2f(x)$。共享专家的输出则走独立支路，在来源 token 的最终输出端加一次。

## 4. 通信量与设备负载

### 4.1 Assignment 数与实际传输量

设一次输入或输出元素占 b 字节，隐藏宽度为 D。逐 assignment 发送完整输入并返回完整结果，跨 rank 的逻辑 payload 为：

$$
B_{roundtrip}=2Db\sum_{r\ne d}C_{r,d}.
$$

它不含索引、协议、对齐和多跳链路重复传输。输入输出精度不同时，系数 $2b$ 改为 $b_{in}+b_{out}$。混合路由表有 18 个 assignment，其中四个留在本 rank，远端为 14 个。D=4、FP64 的实验数据往返共 896 字节；相同形状用 BF16 则为 224 字节。

如果一个 token 的两个专家都在同一目的地，可以先发送一次 x，再在目的地展开给两个专家。令 $U_{r,d}$ 为来源 r 发往目的 d 的不同 token 数，dispatch payload 可降为：

$$
B_{dispatch,dedup}=Db\sum_{r\ne d}U_{r,d}.
$$

报告中的 `skew` 路由把每个 token 都分给 rank 0 的专家 0、1。远端来源共有 6 个 token，对应 12 个 assignment。同一 token 的两个专家共用目的地，因此 BF16、D=4 时，dispatch payload 从 `12×4×2=96 B` 降为 `6×4×2=48 B`。这两个数由已保存的身份与计数推得；第一个数属于逐 assignment 路线，第二个属于按 token—目的地去重的路线。传输内容还需包含目的专家及权重元数据。

目的地若拥有这些 assignment 的权重，还可以先把同一 token 的局部专家结果加权相加，再向来源返回一次。它节省通信，增加目的端的局部归并，并改变浮点求和分组。需要保留每个专家单独输出的其他消费者时，则要保留这些结果。

### 4.2 更多设备为何可能更慢

把 E 个专家分到更多 GPU，可减少每台 GPU 的权重驻留量，却可能增加远端比例和通信参与者。每台设备的工作量由列和 $M_d$ 决定，完成一层还受最慢设备约束。一个近似串行模型为：

$$
T_{layer}\approx T_{route}+T_{dispatch}
+\max_d T_{expert,d}+T_{return}+T_{merge}.
$$

其中通信受消息大小、启动延迟、链路带宽和竞争影响，专家阶段则受 M_e、tile、权重读取与计算效率影响。小 Decode 批次中，减少一次同步或通信往往比提高 GEMM 峰值利用率更值得检查；大批次应同时观察吞吐和热点设备。

实验把所有 token 的两个选择改为专家 0、1 后，接收行数从 `[4,5,5,4]` 变为 `[18,0,0,0]`。单卡上聚成大组可能减少尾部，EP 中则把全部专家工作压到 rank 0。完整性能目标必须包含其他设备的空闲和返回等待。

### 4.3 专家副本与拓扑感知

执行层可以将热点专家复制到多个 rank，调度器把同一个逻辑专家的 assignment 分摊给相同权重的副本。这保持逻辑专家选择，同时消耗额外显存并引入新的放置表。训练还要保证副本参数和梯度一致；推理加载新权重时也需同步更新。

上一章的选择偏置是在模型路由上改变选择机会，副本调度则是在选择以后决定去哪份相同参数执行。两种机制可以结合，但需要分别记录模型的 expert_id 与实际物理副本。

跨节点时，还可按目的节点去重发送，再利用节点内链路分给不同 GPU。V3 报告的跨节点 All-to-All 描述了这种分层转发，把通信组织与有限节点路由配合起来。[V3 §3.2.2](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS2) 推导通信量时，应对节点间和节点内分别建 C/U，分别使用对应链路的成本。

## 5. 通信与计算怎样重叠

### 5.1 从数据依赖确定可并发部分

输入打包完成，通信才可以读它；某个专家所需输入到齐，专家计算才可消费；结果算完，返回通信才可发送；最终合并要等相关结果就绪。允许提前做的是依赖已经满足的工作，例如计算共享专家、处理已到齐的分块或另一批 token。

```text
通信流：       dispatch ──────────────→ return
计算流： 共享 FFN ────→ 等输入 → 专家 GEMM ───→ 等返回 → 合并
                      ↑ 就绪事件                 ↑ 就绪事件
```

整批同步的实现会等待所有 dispatch 完成再进入专家。更细的流水可以按分块交接，但需要更细的就绪计数、buffer 生命周期和尾块处理。过小分块会增加消息与同步次数，也使专家 GEMM 变小。

即使依赖允许并发，通信 kernel 与计算 kernel 也可能争用 SM 和 HBM。理想情况下两项工作重叠后耗时接近两者最大值；实际需要看时间线、并发时各自吞吐，以及同步留下的空隙。

### 5.2 从 DeepEP 的 handle 看交接

固定 [DeepEP V2.6 README](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md) 给出 EPBuffer 的异步接口。以其中的 forward 包装为例：

```python
event = dispatch_forward(...)
# 这里可以执行独立计算。
recv_x, _, recv_topk_weights, handle = event.current_stream_wait()

# 专家计算使用 recv_x，并应用 recv_topk_weights。
event = combine_forward(expert_output, handle)
combined_x, _ = event.current_stream_wait()
```

handle 保存这次分发的布局与返回关系，combine 据此把结果送回。它相当于第四章 inverse 的分布式扩展，还包含实现所需的计数和通信信息。该 expanded 路径由专家计算应用路由权重，combine 对提供的结果求和。新一批路由改变时，要建立与新路由一致的 handle；训练反向可以复用同一次前向的映射。

`do_cpu_sync=True` 允许得到精确接收尺寸和 CPU 专家计数；`False` 使用预留容量和 GPU 计数。后者适合保持固定的宿主调用结构，消费者根据 handle 中的有效区间读取数据；对齐填充与未使用容量分别管理。[接口与使用契约](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md#example-use-in-model-training-and-inference)

这份固定实现使用 DeepJIT/NCCL Gin，设备与软件条件见其 README；这里核对接口契约，CPU 实验仍使用 PyTorch Gloo。EP 概念可以沿用，具体 API 和资源模型应跟随所读版本。

这里建立了整层的交接关系。下一章[设备端通信与计算融合](./11_device_communication.md)继续解释预留容量怎样承接动态路由、远端写入怎样通知消费者，以及 GEMM 怎样按输入分片提前开算。

## 6. 为什么有些 MoE 源码使用 AllReduce

[V3 的最小推理实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L679)采用另一种组织：各 rank 获得相同的输入，只计算自己持有专家的输出贡献，再执行 `dist.all_reduce(y)`。归约后每个 rank 都得到全部路由专家的加权和；共享支路按其 MLP 并行实现计算，再加入结果。

| 路线 | 输入最初的分布 | 通信交接 |
|---|---|---|
| 复制输入＋部分和 AllReduce | 每个专家 rank 看到同一批 X | 各 rank 生成对应部分贡献，再归约 |
| 分片输入＋Dispatch/Combine | 每个 rank 起初只持有自己的 token | 发送给 owner，计算后返回来源 |

它们可以表达同一层数学函数，但持有的数据和通信成本不同。读真实项目时，先确认输入与权重怎样分布，再判断一条 collective 的作用。生产部署还会结合 TP、节点拓扑、精度和服务批次重新安排这条链。

### 6.1 用相同口径计算通信量

设 P 个 rank 最初各有 T 个不同 token，全局共有 PT 个；每个 token 选 k 个专家，输出宽度 D，每元素 b 字节。以下统一计算**每个 rank 发出的 payload 字节数**，接收量另计。采用均衡路由、目的 rank 均匀分布、逐 assignment 发送，不计元数据和协议头。

一个 rank 的 Tk 个 assignment 中，平均 `Tk/P` 个留在本地。因此 dispatch 与返回两个方向共发送：

$$
B_{A2A}=2Tk(1-1/P)Db.
$$

另一条路线让所有 rank 获得全局输入，计算本地专家对所有 token 的部分贡献。Ring AllReduce 把大小为 `PTDb` 的输出数组切成 P 份：ReduceScatter 与 AllGather 各执行 P−1 轮，每轮发送一份 `TDb`，合计：

$$
B_{AR}=2(P-1)TDb.
$$

这个式子从“输入已经复制”开始计算，最终输出也复制在每张卡上。如果原始输入是分片的，先做 AllGather 还需 `(P−1)TDb`。如果后续只需要原始 token 所在 rank 的输出，可以在专家计算后只做 ReduceScatter，把输入 AllGather 与输出 ReduceScatter 配成一条分片到分片路线：

| 路线 | 起始输入 → 最终输出 | 每 rank 发送字节数 |
|---|---|---:|
| Dispatch＋返回 | 分片 → 分片 | $2Tk(1-1/P)Db$ |
| 输入已复制，部分和 AllReduce | 复制 → 复制 | $2(P-1)TDb$ |
| 输入 AllGather＋部分和 AllReduce | 分片 → 复制 | $3(P-1)TDb$ |
| 输入 AllGather＋部分和 ReduceScatter | 分片 → 分片 | $2(P-1)TDb$ |

比较首末两条相同输入输出分布的路线，payload 比为 k/P。以 P=8、T=16、k=2、D=128、BF16 为例，分别发送 14336 B 与 57344 B，比例为 1/4。[CPU 成本核对](../../../../../examples/triton/irregular/ep_protocol.py)枚举八组均衡路由表，逐 rank 数远端 assignment，再对照这个公式。

这个比值可以判断谁更值得减少通信量。实际耗时还要加上动态计数、重排、消息启动、链路竞争和热点等待。小消息可能主要花在启动与同步上；同目的地去重会进一步降低 A2A 的 payload；偏斜时则应回到 C 表逐 rank 计算，而不再采用均匀假设。

## 7. 实际多进程检查与局部推演

从 blog 根目录、已激活课程 Python 环境运行：

```bash
GLOO_SOCKET_IFNAME=lo python examples/triton/irregular/expert_parallel.py
```

脚本启动四个本机 CPU 进程，真实交换计数、输入、身份和输出。每轮分别检查发送/接收计数、assignment 守恒、专家归属、身份往返，以及结果与逐 token FP64 参考的一致性。[选定报告](../../../../../examples/triton/results/irregular/expert_parallel.json)

| 路由输入 | 要核对的情况 | 最大绝对误差 |
|---|---|---:|
| mixed | 来源行数不同，rank 2 无本地 token 却收到五行 | 2.78e-17 |
| skew | 全部发给 rank 0 的两个专家 | 1.39e-17 |
| local | 全部使用本 rank 的专家 | 5.55e-17 |
| empty | 所有进程零行，仍按相同顺序参加通信 | 0 |
| changed | 在同一个进程组内改变路由并重新建立计数/排列 | 8.33e-17 |

1. 对第二节的 C，写出 rank 1 在 dispatch 与返回两个方向的 send/recv counts。rank 2 的本地输入为零，为什么仍需要计算专家？
2. 两个选择都在同一远端 rank。先写出逐 assignment 发送的字节数，再设计去重发送与目的端局部展开的映射。若把权重提前乘进结果，来源端应改哪一行？

当前实证覆盖 CPU 多进程的通信语义与数值，不包含 GPU 多卡的 NCCL、NVLink/RDMA 吞吐或重叠收益。设备扩验应保存每 rank 的计数/时间线、实际网络字节和独立整层计时，并同时检查均衡、偏斜和小批次。训练反向还要沿同一映射传回输入梯度和权重梯度。
