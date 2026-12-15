---
order: 110
title: 设备端通信与计算融合：缓冲、信号与流水
---

# 设备端通信与计算融合：缓冲、信号与流水

专家并行已经确定了每个 token 发给谁，以及专家结果怎样返回。接下来的问题是时间：接收端要等全部 token 到齐才开始计算，还是收到一部分就可以算？如果下一批数据马上到来，上一批占用的接收空间什么时候可以覆盖？

通算融合把这些交接缩小到分片、矩阵 tile 或流水缓冲。它需要三类信息共同工作：**地址告诉生产者往哪里写，有效范围告诉消费者哪些数据存在，就绪与归还信号规定何时可读、何时可覆盖。** GEMM 再根据这些信息调度矩阵任务。下面先建立这个协议，再看 DeepEP 的缓冲与传输、Triton-distributed 的真实 GEMM 等待代码，以及不同融合方式的成本。

## 1. 动态路由怎样进入固定的调用结构

### 1.1 容量与有效长度

路由后才知道每台卡收到多少 token。直接实现可以先交换 counts，再按接收总数分配张量，最后传数据。上一章的 Gloo 实验在 CPU 上完成这些步骤；如果把 counts 放到 GPU、再调用 `.tolist()` 让宿主按结果分配，就需要等 GPU 计数可供 CPU 读取。

固定调用结构采用另一种表示：提前确定接收容量，把每轮的有效长度留在设备内存中。例如接收 buffer 有 1024 行，本轮收到 317 行，消费者只读取 `[0,317)`。下一轮收到 420 行时，改变的是计数内容和有效区间，容量与调用参数结构可以保持。

对于专家计算，还需要每个专家的起止位置，通常保存设备端前缀和。GEMM 按前缀和生成有效行，尾部用 mask 或填充处理。**固定容量把动态形状问题转成了动态索引问题**，正好接上前面的 Grouped GEMM。

设 P 个 rank，每个 rank 最多 $T_{max}$ 个 token，每 token 选择 k 个互异专家，当前 rank 持有 $E_{local}$ 个专家。去重接收与本地展开有不同上界：

$$
N_{unique}\le PT_{max},\qquad
N_{expanded}\le PT_{max}\min(k,E_{local}).
$$

前一个上界按 token 计，后一个按 token—本地专家 assignment 计。若每个专家都要把行数补到 a 的倍数，还需要为各组的尾部预留空间。

### 1.2 DeepEP 怎样选择分配尺寸

固定 DeepEP V2.6 的 [EPBuffer C++ dispatch](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp#L628)有两条分支。`do_cpu_sync=True` 时，CPU 在映射的 host workspace 中等计数就绪，然后得到精确接收尺寸；`False` 时，直接按上界确定尺寸：

```cpp
num_recv_tokens = num_max_tokens_per_rank * context->num_ranks;
num_expanded_tokens = context->num_ranks * num_max_tokens_per_rank
                    * std::min(num_topk, num_local_experts);
num_expanded_tokens += (expert_alignment - 1) * num_local_experts;
num_expanded_tokens = math::align(num_expanded_tokens, expert_alignment);
```

最后两行预留每个专家的对齐尾部，再对总容量对齐。比如 P=4、$T_{max}=4$、k=2、本地两个专家、a=4，展开容量按 `align(32+6,4)=40` 行准备；实际路由只占其中若干行。计数与前缀和说明哪些区间有效。

随后 `torch::empty({num_allocated_tokens, hidden}, ...)` 创建接收输出。这里要区分初始化时注册的通信 workspace、一次调用的接收张量，以及 CUDA Graph 捕获后可重放的分配地址。它们的共同目标是让本轮路由结果不用回到 CPU 决定尺寸；并非所有张量都必须在进程启动时一次性分配。

CUDA Graph 固定的是宿主提交的执行结构；kernel 内仍可以根据设备计数循环、索引和加 mask。NCCL 支持 collective 与点对点通信的 graph capture。静态参数的 collective 可以捕获；变长计数如果每轮都要回到 CPU 决定 split sizes 或分配尺寸，就需要重新设计这段交接。[NCCL CUDA Graph 支持](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2262/user-guide/docs/usage/cudagraph.html)

固定 padding 的 collective 也能避免动态宿主决策，代价是发送空位；设备端变长传输可以保留动态有效长度，但增加计数、寻址和同步协议。选择时要同时考虑空位比例、容量上界和消息调度成本。

## 2. 从远端地址到数据可见

### 2.1 对称窗口解决寻址

普通指针只说明本进程中的地址。跨设备通信还要说明目标 rank、已注册的窗口和窗口内偏移。所谓对称内存，是让参与者对相应分配建立一致的组织关系，使本地的某个槽位能够对应到另一 rank 的同一逻辑槽位。

NCCL Gin 的单边 put 用目标窗口和 offset 描述远端地址；DeepEP 的包装还提供 `get_sym_ptr`，在可直接访问的同域 GPU 上取得映射指针。对称关系提供可计算的地址约定，远端指针数值与本地虚拟地址是否相等取决于具体机制。[Gin 地址接口](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2312/user-guide/docs/api/device_gin.html)

一种容易推演的槽位安排是：目标 rank 为每个来源保留 $T_{max}$ 个 token 位置，来源 r 的第 q 个去重 token 写到 `r*Tmax+q`。同一个 token 指向本 rank 的多个专家时，输入只到达一次，接收端再展开。紧凑排列还能节省空间，但需要先交换计数或预约写入区间。

### 2.2 三种“完成”对应三种复用权限

传输发起以后，至少要区分以下状态：

| 状态 | 谁可以继续做什么 |
|---|---|
| 发送源已被传输引擎消费 | 发送方可以复用源 buffer |
| payload 已在接收端可见，且就绪通知生效 | 接收方可以开始读取目的 buffer |
| 接收方最后一次读取已完成 | 目的槽位可以归还，供下一批覆盖 |

发送源可复用时，接收端的 GEMM 可能还没有启动；接收数据已就绪时，GEMM 又可能还要读它很多次。这就是为什么“传输完成”和“槽位可以覆盖”需要不同的判据。

对直接设备写，生产者在数据写入之后发布 release 信号，消费者用匹配作用域的 acquire 等待把后续读取排在信号之后。对 NIC/RDMA、TMA 等异步引擎，还必须接上该引擎规定的完成和可见性协议。一个普通线程 fence 只约束它覆盖的操作，无法独自证明远端 DMA 已完成。

例如 Gin 的 put 可以携带远端 signal：观察到这个 signal 才具有相应 payload 的可见性保证；不同 signal 类型对“更早的其他 put”有不同保证。其 `flush` 对 put 提供本地源已被消费的条件，远端交付还要按相应通知/屏障契约判断。[Gin 的 put、signal 与 flush](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2312/user-guide/docs/api/device_gin.html)

### 2.3 DeepEP 的传输与交付链

固定 [dispatch_impl](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L331)先对目的 rank 去重，用原子计数为 token 分配目的槽位，再根据路径发送：可直接访问的 peer 使用映射指针；RDMA 路径先把 shared 中的 token 写入发送 buffer，等待这次 TMA 写入满足要求后，再发 Gin put。

这段真实源码呈现了两个不同的等待边界：

```cpp
// RDMA 路径：发送 buffer 必须先可供 Gin 读取。
ptx::tma_store_wait<1>();
__syncwarp();
if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                   send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
}
```

循环结束后，源码进入 `comm::gpu_barrier`，再触发接收拷贝 epilogue。这个屏障的[实现](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/comm/barrier.cuh#L213)依次处理 TMA stores、需要参加的本地 grid 同步及设备间 barrier。NVLink 路径使用 system-scope release/acquire 信号；Gin 路径管理各通信 context、发送 barrier 信号并等待其他 rank。

NVLink 分支的关键动作分别是发布与检查：

```cpp
ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);
// 接收端的等待循环：
const auto signal = ptx::ld_acquire_sys<int>(signal_ptr);
if (signal == target)
    return true;
```

`rel_sys` 把发布放在需要交付的数据之后，`acquire_sys` 为后续消费者建立读取顺序。该实现用 phase 选择信号位置，用 sign 切换加减与目标值，避免反复把同一个“完成”值当作新一轮结果。这里发布的是设备间 barrier 的到达状态；每个可复用 token 槽位的消费状态还需要由其使用者管理。

因此这条数据链是“构造 token → 搬到传输可读取的位置 → 发往 peer → 完成接收交付 → 整理输出”。它展示的是通信算子的实现。要让专家 GEMM 在更小输入片段到达时就开算，还需要把就绪边界暴露给计算方。

## 3. 接收槽位的生产者—消费者协议

### 3.1 就绪与归还构成一个闭环

给每次使用标一个递增的世代 g，协议可以写成：

```text
生产者取得槽位 → 写入第 g 代 payload → 发布 ready(g)
                                            ↓
消费者等待 ready(g) → 读取、计算 → 最后一次读取结束 → 归还 credit(g)
                                                              ↓
                                               生产者写第 g+1 代
```

![接收槽位的就绪与归还协议](../images/moe_slot_protocol.svg)

图中上半段建立“可读”，下半段建立“可覆盖”。环形缓冲会把多个世代映射到同一个槽位，因而信号需要区分世代或相位。只保留一个始终为 1 的 ready 标志，下一轮就可能把上一轮的完成状态当成新数据就绪。

归还还取决于最后一位读者。若两个 GEMM 分块都要读取同一 token，先完成的分块只能释放自己的引用；槽位要等两者都完成读取后才能复用。若数据已经完整搬到后续计算独占的 shared/register 空间，可在原 buffer 的最后一次读取完成时归还，让后续计算与下一轮传输重叠。

### 3.2 从整批 barrier 缩小到分片就绪

把一个接收区域划成多个 chunk，每个 chunk 有独立有效范围和 ready 状态。GEMM tile 只需等待自己覆盖的那些 chunk。设 tile a 的输入集合为 $R(a)$，chunk c 包含的有效元素为 $V(c)$，启动的前提是：tile 所需的元素均被已就绪 chunk 覆盖，且本 tile 使用期间这些元素保持有效。

一个 chunk 若由多个来源共同填充，就绪条件必须涵盖全部预期生产者。可以为每个来源设置独立信号，或者在完成各自写入后递增带世代的完成计数。零 token 的来源也要通过已知零计数或明确完成通知退出等待条件，否则消费者会等一份永远不会发送的数据。

扩大 chunk 可以摊薄通知成本，但推迟最早可算时间；缩小 chunk 可以提前流水，却增加信号、队列和不完整 tile。这是通信分片与 GEMM 分块需要一起决定的原因。

### 3.3 用事件交错找到错误

[ep_protocol.py](../../../../../examples/triton/irregular/ep_protocol.py)枚举两个参与者对同一槽位的所有可行事件交错。payload 有两个 word，分别保存本轮的世代值；生产者连续发送两代，消费者检查每次读到的值。事件 `w0/w1` 表示对应 word **已经在目的端可见**，`signal` 表示发布完成。

正确规则是 `w0 → w1 → signal → wait → r0 → r1 → credit`，下一代的首写还要等 credit。逐个去掉约束，得到三种实际反例：

| 改动 | 枚举得到的错误 |
|---|---|
| 提前 signal | 第二代 signal、w0 已完成，消费者却从 word 1 读到第一代值 |
| 写下一代前不等 credit | 消费者还在处理第一代，却从 word 0 读到第二代值 |
| 等待时只检查 ready 非零 | 第二次 wait 被第一代信号满足，混读两代 payload |

最后一种错误在报告中的关键顺序为：

```text
P0:w0 → P0:w1 → P0:signal
C0:wait → C0:r0=1 → C0:r1=1 → C0:credit
P1:w0 → C1:wait → C1:r0=2 → C1:r1=1（应为 2）
```

模型把远端可见性当作事件的前提，用来检验协议顺序。真实设备实现还要证明通信原语把写入、发布、等待映射到了这些事件，并覆盖它所使用的内存作用域与异步引擎。

## 4. GEMM 怎样在通信中途开始计算

### 4.1 三种重叠粒度

| 组织方式 | 谁等待什么 | 主要机会与成本 |
|---|---|---|
| 不同 stream 上放独立工作 | 专家计算等整批输入；共享 FFN 或其他微批次可先执行 | 接口简单；依赖边界较粗 |
| 分片就绪后计算 | 通信与 GEMM 可以是独立 kernel；GEMM tile 等对应 chunk | 提前计算部分结果；新增信号与任务次序 |
| 在计算 kernel 中组织收发 | 计算的 prologue/epilogue 或专用 warp 发起通信 | 可省中间交接和启动；通信状态增加资源占用与等待链 |

细粒度重叠的关键是缩小等待对象。独立 kernel 也能按 tile 交接；合为一个 kernel 后，仍需安排好生产者和消费者的进度。

### 4.2 Triton-distributed 的 tile 等待代码

固定 [AllGather＋GEMM 官方示例](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/tutorials/07-overlapping-allgather-gemm.py#L175)把全局输入按来源 rank 分片。GEMM 已知当前 tile 的起始行 `offs_am`，先求它覆盖的来源范围：

```python
rank_beg = offs_am // M_per_rank
rank_end = (min(offs_am + BLOCK_SIZE_M, M) - 1) // M_per_rank
token = dl.wait(ready_ptr + rank_beg,
                rank_end - rank_beg + 1,
                "gpu", "acquire", waitValue=ready_value)
a_desc = dl.consume_token(a_desc, token)
```

假设每个来源贡献 96 行，tile 从第 64 行起、包含 64 行，它覆盖 `[64,128)`，因此要等来源 0 和 1；从第 192 行起的同样大小 tile 只需等来源 2。等待范围由实际地址覆盖推得，其他来源可以继续通信。

`wait` 返回的 token 建立了编译器可见的依赖。`consume_token` 把这个依赖接到 A 的描述符，随后执行的 `a_desc.load(...)`、`tl.dot(...)` 就能沿着“就绪后读取”的顺序生成。生产者在节点内采用 copy engine 拷贝并发信号，节点间路径调用 NVSHMEM `putmem_signal_block`；消费者使用与传输交付相接的本地就绪状态。

这个示例使用 AllGather，所以每个来源的行区间固定。迁移到 MoE 时，来源区间和专家区间由 counts/offsets 生成，还要把每个 GEMM tile 对应到已经到达的专家输入。索引映射是上一章的工作，按这些映射建立细粒度就绪依赖是这里新增的工作。

### 4.3 资源预算与前向进展

消费者在 GPU 上自旋等待也会占用执行资源。假设所有可驻留 CTA 都被等待数据的 GEMM 占满，而产生数据的通信 CTA 尚未调度，双方就无法前进。依赖图中的“通信先于读取”还要有可执行的资源安排支持。[NVSHMEM 的 CUDA 调度与进展约束](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html)

上述 Triton-distributed 示例把跨节点通信的 CTA 数计为 `num_ag_sms=n_nodes-1`，再将 persistent GEMM 的任务数限制到 `SM_count-num_ag_sms`。这是一种为通信留出资源的具体安排。实际能否共同驻留，还取决于寄存器、shared memory、CTA 大小和启动顺序。

融合 kernel 中的通信 warp 也有同样的成本：它要保存地址、队列、计数和信号状态；GEMM 要保存累加器和流水状态。寄存器与 shared 占用增大可能减少驻留，长延迟远端访问可能阻塞计算的输出阶段。分析融合收益时，需要把减少的交接成本与新增的资源、依赖成本一起计入。

## 5. 分片大小、Prefill 与 Decode

### 5.1 流水收益来自哪里

考虑 q 个等大 chunk，通信串行处理它们，每块通信时间 c，计算串行处理它们，每块计算时间 g；两条执行资源可以并行，且没有相互降速。则串行总时间为 `q(c+g)`，两级流水为：

$$
T_{pipe}=c+g+(q-1)\max(c,g).
$$

第一块需要先收到再计算；进入稳态后，较慢阶段决定推进速度；最后还要排空。若每块通信还包含固定启动成本 $\tau$，总有效 payload 为 B、有效链路带宽为 $\beta$，则：

$$
c(q)=\tau+\frac{B}{q\beta}.
$$

增加 q 降低单块的数据传输时间，也将启动成本支付 q 次。计算端还可能因 M tile 变小而降效，所以实际 g(q) 需要测量。

配套模型设整批 payload 的理想传输时间为 8、整批计算为 24、每块启动成本为 0.2，单位为任意时间单位。事件模拟与上式一致：q=1 时为 32.2，q=8 时为 25.2，q=128 时增至 33.7875。分得太碎后，累计启动成本开始主导通信。

### 5.2 两种负载强调不同成本

Prefill 常有较多 token，能组成较大的矩阵和消息。可以优先减少重复传输、利用节点内带宽聚合数据、保持充足流水，并检查最繁忙目的地。Decode 每步的活跃 token 较少，更容易受通知、启动、host 往返和尾延迟影响；固定容量、少轮交接、快速设备端发起更值得检查。实际请求批次和路由分布决定它落在哪个区域。

两种负载对应不同参数与执行路径，也可以由统一 API 选择。固定 [DeepEP V2.6](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)已经采用统一 EPBuffer 与 NCCL Gin，通信 kernel 使用 SM；读旧版 NVSHMEM、低延迟 hook 或零 SM RDMA 路径时，需要保留它们所属的版本。设备发起通信描述的是发起位置，具体需要哪些 SM、NIC 或后台服务，应检查对应实现。

## 6. 通算融合库分别接管什么

### 6.1 从通信原语到计算调度

| 实现与固定材料 | 主要接管的工作 | 读代码时关注的交接 |
|---|---|---|
| DeepEP V2.6 | MoE dispatch/combine、去重、路由元数据与通信 buffer | 有效计数、handle、通信完成与输出整理 |
| Flux `19831ca2` | GEMM 与通信的联合调度，包括 MoE 分组路径 | tile 顺序、通信 I/O 插入位置、计算资源保留 |
| Triton-distributed `5faca681` | 用设备通信原语和依赖表达构建分布式 kernel | put/signal/wait、消费 token、GEMM tile 的就绪集合 |
| Ascend C / MC²，CANN 8.0.RC3 文档 | 在 AI Core 侧编排计算与 HCCL 通信任务 | Prepare、Commit、Wait 及计算缓冲的交付时机 |

Flux 的[设计说明](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md)给出两种值得对照的路径：AllGather＋GEMM 可以让 copy engine 与 GEMM 分别执行，GEMM threadblock 等所需数据；Ampere 的 GEMM＋ReduceScatter 可以在 epilogue 中发往目标 rank。其 Hopper 讨论进一步指出，远端 I/O 的长等待可能在 persistent warp-specialized GEMM 的高效流水中形成空隙，因而需要重新分工。

这个差别连接到前面的寄存器与流水章节：把 I/O 放进 epilogue 能提前发送结果，也会延长该计算任务的存活时间。GEMM 的输出块、通信分片、等待对象与资源分配必须作为一组设计。

### 6.2 Ascend MC² 的任务交付

[CANN 8.0.RC3 Hccl 使用说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/apiref/ascendcopapi/atlasascendc_api_07_0801.html)把 AI Core 上的 Hccl 对象作为通信客户端，AI CPU 服务端组织通信任务。Prepare 类接口先描述任务并取得 handle，Commit 宣布输入已具备执行条件，Wait 等相应通信完成。

先通信再 Matmul 时，客户端提交通信，等待需要的数据，再做矩阵计算。先 Matmul 再通信时，可以提前准备通信任务，矩阵输出完成后再 Commit；缓冲复用还须满足最后一次使用的条件。将任务分成多轮，就能让相邻轮的计算和通信交错。这里复用的是同一条“准备任务—输入就绪—执行—结果可消费”的协议，执行部件换成了 Ascend 的计算与通信服务。

因此，选择这类库时应先确定缺少哪层能力：高效的 MoE 数据交换、能够读取动态专家区间的 GEMM，还是把二者按 tile 联合调度。然后检查它接收什么元数据、承诺哪种就绪状态，以及留给调用方哪些生命周期责任。

## 7. 实验与局部修改

从 blog 根目录运行 CPU 协议与成本模型：

```bash
python examples/triton/irregular/ep_protocol.py
```

[参考报告](../../../../../examples/triton/results/irregular/ep_protocol.json)保存完整错误轨迹、八组通信量核对和七组流水模型值。它与上一章的真实 Gloo 进程交换分别回答“顺序是否足够”与“映射是否真的往返正确”。

1. 把消费者的 `credit` 移到 `r0` 与 `r1` 之间，再运行枚举。找出哪次覆盖使第二个 word 出错，并写出允许提前归还所需的额外条件。
2. 在流水模型中把每块启动成本从 0.2 改为 1，比较 q=8 与 q=128。再让计算时间随分块变小而增长，观察最佳分片数怎样变化。

本章的设备路径由固定源码与官方通信契约支持；本地执行的是 CPU 梯度、协议与成本检查。多 GPU 的通信吞吐、CUDA Graph 重放和实际重叠需要在相应设备上测量，分别保存路由分布、资源配置、时间线与独立整层计时。

把通信放回[一份完整模型的执行过程](../../index.md#执行系统与分布式编译)，还会遇到同样的交接。一次调用返回，先前排入队列的计算可能还在读旧数据。沿 [Inductor 的存储与执行](../../pytorch-compiler/inductor/07_memory_runtime.md)追一块缓冲区，看生成的调用者知道它的哪些用途，哪些等待还要靠执行系统来保证。
