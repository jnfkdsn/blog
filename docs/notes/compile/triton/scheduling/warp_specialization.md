---
order: 70
title: Warp 专职分工与生产消费协议
---

# Warp 专职分工与生产消费协议

矩阵流水中有两种持续进行的工作：把下一块 A、B 搬进 shared memory，以及让矩阵单元使用已经到达的 A、B 更新部分和。软件流水已经允许它们在时间上重叠；warp specialization 进一步把发起这些工作的线程分开，让生产者和消费者各自推进循环。

这一变化带来新的编译问题。同一个循环拆成两段以后，原来的先后顺序要变成跨组交接：消费者怎样知道数据已到齐，生产者怎样知道某个槽已经可以覆盖，各组又需要多少 warp？下面从这三项决定走到真实的分区、barrier 和线程分流。矩阵指令与 TMEM 的前置关系见[Hopper 与 Blackwell 的矩阵流水](../backends/hopper_blackwell.md)。

## 1. 分工的对象、收益与成本

普通流水里，同一组 warp 执行地址计算、发起搬运、发起矩阵计算以及等待。专职化把一部分指令交给生产者，另一部分交给消费者。生产者可以在消费者计算当前 tile 时更新下一轮坐标、等待空槽并启动搬运；消费者集中维护累加状态和计算进度。每组需要保持的局部状态也随职责改变。

分工成立需要有可分开的工作，以及有明确完成条件的交换数据。矩阵单元读 shared memory 的操作可能异步进行：线程刚发出 MMA 时，输入仍在被使用。释放槽位必须接到矩阵操作的完成事件。

它也增加资源开销：专职 warp 占用线程与寄存器资源，交接需要 barrier，提前搬入的块需要多槽 shared memory。若搬运足够快、循环很短，分区和交接的开销可能超过重叠收益。若生产者不足，消费者会在 ready 上等待；若消费者不足，生产者会在 empty 上等待。线程分工和缓冲深度因此是需要一起考察的选择。

```mermaid
flowchart LR
  P[生产者：等空槽、计算地址、发起 TMA] -->|数据到达 full| S[shared 环形缓冲]
  S -->|等待 full 后使用| C[消费者：发起 MMA]
  C -->|MMA 完成后发出 empty| P
  C --> T[TMEM 部分和]
  T -->|最后一轮完成| O[读回、转换与输出]
```

full 保护“先写好再读”，empty 保护“读完再覆盖”。同一块输入上的这两条依赖共同构成一个循环协议。

还可以用稳态供给速度判断怎样分工。设生产侧平均每 $T_P$ 时间交付一个 tile，计算侧平均每 $T_C$ 时间完成一个 tile；缓冲充足、两侧能独立推进时，持续处理一块的间隔至少为 $\max(T_P,T_C)$。这里的时间应包含各自实际受到的带宽、发射和计算资源限制。两侧争用同一资源时，间隔还会增长。增加消费者 warp 只有在计算侧限制吞吐、且这些 warp 能增加有效处理能力时才有帮助。

缓冲槽主要容纳“已经发起，但尚未结束使用”的 tile。若一个槽从被占用到归还平均持续 $L$，希望每隔 $T$ 推进一块，稳定循环至少需要容纳约 $L/T$ 个在途块；具体取整和同一时刻能否复用，还要看[多缓冲的生产与归还顺序](../memory/buffering.md)。增加槽数可以吸收延迟、让生产者提前工作；当慢的一侧已经持续忙碌时，再加槽通常只会增加 shared 占用。warp 数决定两侧能做多少工作，槽数决定这些工作可以相隔多远。

## 2. 从一个循环得到两组工作

[实验程序](../../../../../examples/triton/warp_specialization/observe.py)计算 `A[64,256] × B[256,64]`，输入 FP16、累加和输出 FP32。每轮 K 前进 32，共处理八对输入块。下面是生成程序中的完整计算函数：

```python
@triton.jit
def gemm(a,b,c,K:tl.constexpr,WS:tl.constexpr):
    ad=tl.make_tensor_descriptor(a,[64,K],[K,1],[64,32])
    bd=tl.make_tensor_descriptor(b,[K,64],[64,1],[32,64])
    acc=tl.full((64,64),0,tl.float32)
    for k in tl.range(0,K,32,warp_specialize=WS):
        av=ad.load([0,k]);bv=bd.load([k,0])
        acc=tl.dot(av,bv,acc)
    pos=tl.arange(0,64)[:,None]*64+tl.arange(0,64)[None,:]
    tl.store(c+pos,acc)
```

`WS` 控制循环的 `warp_specialize` 属性；两种配置计算同一个矩阵。目标固定为 SM100，初始 `num_warps=4`、`num_stages=3`。在矩阵改写和 TMEM 分配外提之后，循环已经含有两个描述符加载和一个 `tc_gen5_mma`。

### 2.1 按依赖划分任务

`PartitionScheduling` 先建立循环内的依赖图，包括循环携带值；描述符加载、TMEM 访问、MMA 等数据操作成为划分任务的关键节点。接着合并适合一起执行的节点：加载可以归入搬运分区，MMA 可以归入计算分区，地址和控制计算根据使用位置归入相应分区。若两组都需要一项简单的索引计算，编译器可以在两组中分别生成它。

主例的[分区结果](../../../../../examples/triton/results/warp_specialization/sm100_ws/partitioned.mlir)给两个加载标记 `ttg.partition = [2]`，给 MMA 标记 `[1]`。例如 A 的加载为：

```mlir
%15 = tt.descriptor_load %0[%c0_i32, %arg3] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<64x32xf16, #shared> -> tensor<64x32xf16, #blocked1>
```

循环仍只有一份，属性表达每项工作将交给谁。这个阶段保留原来的 SSA 依赖，下一步要把跨分区依赖变成双方都能访问的存储和同步对象。

关键实现是 [PartitionScheduling.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionScheduling.cpp)中的 `initialPartition`、`mergePartitions` 及分区传播。入口只处理带 `tt.warp_specialize` 属性的循环；MMA 与加载的合并启发式依据操作种类及依赖关系建立分区。

### 2.2 把跨区数据变成 aref 协议

`nvws.aref` 把缓冲区和生产消费关系放在一起表达。生产者 `put.enter` 取得可写的槽，`put.exit` 标记本次生产的完成方式；消费者 `get.enter` 取得已就绪的槽，`get.exit` 标记何时结束使用。

例如 A 的 [aref 产物](../../../../../examples/triton/results/warp_specialization/sm100_ws/aref.mlir)连续三行是：

```mlir
%buffers_5, %token_6 = nvws.aref.put.enter %6 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 1x64x32>, !ttg.async.token
nvws.descriptor_load %0[%c0_i32, %arg3] 4096 %buffers_5 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : !tt.tensordesc<64x32xf16, #shared>, i32, i32, !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 1x64x32>
nvws.aref.put.exit %6, %token_6 [#nvws.async_op<tma_load>] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 2>} : <[!ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>]>, !ttg.async.token
```

`%buffers_5` 是本轮可写的 shared 视图，`%token_6` 把 enter 和 exit 配对。4096 来自 `64×32×2` 字节；`async_op<tma_load>` 指定写入由 TMA 异步完成。相应的消费者退出带 `async_op<tc5mma>`，表示 MMA 完成以后才能释放这块输入。

aref 在这里解决“跨分区如何表达完成关系”。具体使用几个槽、哪一个 barrier、哪一轮 phase，交给后面的 `LowerAref`。

## 3. 两种 barrier 怎样保护三槽缓冲

`LowerAref` 把 A、B 扩展成 `3×64×32` 和 `3×32×64` 的 shared 缓冲，生成两套按槽索引的 barrier。一套 empty 表示旧输入使用结束；另一套 full 表示当前输入已经到达。A、B 具有同样的消费时机，后续合并使一对输入共享一个 full 完成事件。

### 3.1 生产者：等待覆盖许可，再发起搬运

[最终 TTGIR](../../../../../examples/triton/results/warp_specialization/sm100_ws/ttgir.mlir)的 `partition1` 是搬运区。它先等待 empty：

```mlir
%36 = ttg.memdesc_index %arg7[%33] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
ttng.wait_barrier %36, %35 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
```

`%33` 是本轮槽号，`%35` 是该槽对应的 empty phase。之后取得 A、B 的槽视图 `%37`、`%38`，把当前 full barrier `%39` 的期待字节数设为 8192，再启动两次搬运：

```mlir
ttng.barrier_expect %39, 8192, %true_5 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
ttng.async_tma_copy_global_to_local %arg9[%c0_i32_4, %arg11] %37, %39, %true_5 : !tt.tensordesc<64x32xf16, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
ttng.async_tma_copy_global_to_local %arg10[%arg11, %c0_i32_4] %38, %39, %true_5 : !tt.tensordesc<32x64xf16, #shared1>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
```

8192 是 A 的 4096 字节与 B 的 4096 字节之和。两次 TMA 完成都会计入同一个 full barrier；消费者等到这一对输入完整到达才开始读。

这条决定可以在 [LowerAref.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/Dialect/NVWS/Transforms/LowerAref.cpp)的 `lowerTMALoad` 找到：收集写入同一 aref 的 descriptor load，把各自 `txCount` 相加，生成 `BarrierExpectOp`，随后把加载改为绑定该 barrier 的 TMA 操作。`rewritePutEnterOp` 负责在写入前插入 empty 等待。

### 3.2 消费者：等待到齐，把释放接到 MMA 完成

计算区 `partition0` 先等待 full：

```mlir
%37 = ttg.memdesc_index %arg3[%34] : !ttg.memdesc<3x1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
ttng.wait_barrier %37, %36 : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
```

随后用 A、B 当前槽更新 TMEM 部分和。最后一个操作数 `%41` 指向对应的 empty barrier：

```mlir
ttng.tc_gen5_mma %38, %39, %40, %arg12, %true_5, %41[%true_5] {is_async} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
```

`{is_async}` 允许线程在矩阵工作完成前继续推进；`%41[%true_5]` 把输入槽的释放接到异步矩阵工作的完成。生产者下一次复用该槽时，会等待这个事件。若在线程发起 MMA 后立刻释放，下一次 TMA 就可能覆盖矩阵单元尚未读完的数据。

八轮全部发起后，计算区还对 TMEM 结果发出完成通知。默认分区等结果完成，再把 TMEM 部分和读回并写出。输入槽的复用与最终结果的读取分别有自己的完成关系。

### 3.3 槽号与 phase 一起推进

对第 `t` 对输入，槽号为 `t % 3`。每复用一轮槽，phase 翻转一次。实际生成循环里，计算区等待 full 的 phase 与搬运区等待 empty 的 phase 相反：

| 输入块 t | K 起点 | 槽 | full 等待 phase | empty 等待 phase |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 1 |
| 1 | 32 | 1 | 0 | 1 |
| 2 | 64 | 2 | 0 | 1 |
| 3 | 96 | 0 | 1 | 0 |
| 4 | 128 | 1 | 1 | 0 |
| 5 | 160 | 2 | 1 | 0 |
| 6 | 192 | 0 | 0 | 1 |
| 7 | 224 | 1 | 0 | 1 |

barrier 初始化于 phase 0。最初 empty 等待使用 phase 1，让尚未被消费的初始空槽直接可用；最初 full 等待 phase 0，要等第一次搬运完成。之后双方逐代翻转。这样，同一个 shared 地址在第 0、3、6 块中被复用时，每次都等待对应一代的完成事件。

槽号解决“在哪块存储”，phase 解决“这块存储的哪一轮”。漏掉 empty 等待会允许覆盖未读完的块；漏掉 full 等待会允许读取尚未到齐的块；双方 phase 推进不一致则可能接受旧事件或一直等待。

## 4. 分区如何得到具体 warp

`PartitionLoops` 根据分区属性克隆出各自的循环，并显式传入捕获值；`LowerWarpGroup` 生成 `ttg.warp_specialize`。最初两组工作各分到 4 个 warp。随后 `OptimizePartitionWarps` 估计各区的张量寄存器需求，尝试缩小分区。

本例计算区只发起异步 MMA，输入是 shared 视图、累加状态留在 TMEM，可以缩到 1 个 warp。搬运区受该版本的 TMA 吞吐启发式约束，保留 2 个 warp。源码中的下限规则为：

```cpp
if (isa<ttng::TMALoadLikeOpInterface>(op))
  *minWarps = 2;
// TMEM ops require at least 4 warps to be able to read all lanes.
else if (isa<ttng::TMEMLoadOp, ttng::TMEMStoreOp, ttng::TMEMAllocOp>(op))
  *minWarps = 4;
```

这两条规则的理由不同：TMA 下限服务于吞吐；TMEM 读写的下限服务于数据 lane 覆盖。TMEM 的最终读取留在默认四个 warp 中，因而计算分区可以缩小。修改分区内容，例如把 TMEM load 移进去，会影响它的 warp 下限。

[OptimizePartitionWarps.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/OptimizePartitionWarps.cpp)还用最大张量占用估算寄存器压力，比较缩小后每线程需要的寄存器与可分配资源；布局随 warp 数变化重新调整。

### 4.1 从三个工作 warp 到八个启动 warp

`AllocateWarpGroups` 保留默认的四个 warp，把额外分区按大小分配到 warp group。两个工作分区需要 `2+1=3` 个 warp，补齐一个空 warp 后组成四个额外 warp。因此[分配后 IR](../../../../../examples/triton/results/warp_specialization/sm100_ws/allocated_warps.mlir)的总数为 8，最终 PTX 为 `.reqntid 256`。

| warp ID | 工作 |
|---|---|
| 0–3 | 初始化、默认分区、最终 TMEM 读回与输出 |
| 4–5 | 搬运分区 `partition1` |
| 6 | MMA 分区 `partition0` |
| 7 | 对齐补入的空分区 |

`ConvertWarpSpecializeToLLVM` 读取线程的 warp ID，比较它是否小于默认 warp 数，再把额外 warp 分派到对应区域。分区内使用相对 warp ID，使本区布局中的 warp 0 指向实际分配的起始 warp。这把 IR 的“某组负责什么”落实为每个线程运行哪段代码。

## 5. 两个受控对照

保持算法和 K 长度，改变专职化开关及缓冲深度，离线编译结果如下。shared 是整个 kernel 的分配总量，包含输入槽、barrier 及其他暂存。

| 配置 | 总 warp 数 | shared 字节 | TMEM 列数 |
|---|---:|---:|---:|
| 普通流水，3 stages | 4 | 24624 | 64 |
| 专职流水，3 stages | 8 | 24780 | 64 |
| 普通流水，2 stages | 4 | 16416 | 64 |
| 专职流水，2 stages | 8 | 16556 | 64 |

三槽专职化主要增加了工作 warp 和交接状态；A、B 的槽数量保持三份。把 stages 降到 2 时，输入槽减少一对，节省8192字节，barrier等状态也相应缩小。MMA每轮计算的形状与总的八轮K计算保持不变。

性能取决于这些资源换来了多少重叠。减少一槽可以降低 shared 占用，也缩短了生产者提前准备的距离；增加工作 warp 可以推进不同控制流，也占用更多 CTA 资源。观察时间线与寄存器、shared 限制以后，才能决定哪种配置适合具体形状。

## 6. 源码路径与练习

[AutomaticWarpSpecialization.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp)把这条处理链组织在一起：

```text
PartitionScheduling：确定每项工作归属
    → InsertAref / InsertTmemAref：表达跨区交接
    → LowerAref：生成多槽、barrier 与异步完成关系
    → PartitionLoops / LowerWarpGroup：生成独立区域
    → ScheduleLoops / Pipeline：安排区内工作
    → OptimizePartitionWarps：按职责与资源缩减 warp
    → AllocateWarpGroups / LLVM lowering：分配与分流
```

最后两步位于外围后端 pipeline；它们继续处理自动专职化建立的区域。完整命令和各阶段文件见[实验入口](../../../../../examples/triton/warp_specialization/README.md)。

1. 用 `--stages 2` 生成新结果。找出 A、B 缓冲的第一维、槽号回绕常量和 phase 翻转处，推演第 0、2、4 块怎样使用槽 0。核对工作分区的 warp 数是否改变。
2. 对照 `sm100_ordinary` 与 `sm100_ws`。找出输入完成等待、TMEM 部分和与最终读回的位置，解释前者怎样在一组控制流中安排工作、后者怎样通过两个区域交接。
3. 在[协议模型](../../../../../examples/triton/warp_specialization/protocol_model.py)中运行两槽、三槽的状态枚举，查看去掉 empty 或 full 等待后的第一条违规事件序列。再考虑“发起 MMA 后立即释放”会把哪个完成事件提前。

## 7. 版本与验证范围

以上以 Triton 3.8.0 固定源码的 SM100 自动分区路径为准：四组完整离线编译，逐 Pass IR、LLVM、PTX 与目标二进制生成通过；CPU 模型枚举八组有限状态并检查两个缺失等待反例。模型用于说明协议，SM100 的数值执行与性能仍需 Blackwell 设备测量。

Hopper 在同版本中使用独立的 `NVGPUWarpSpecialization` 路径；WGMMA、累加寄存器和消费者分区的组织有所不同。可从官方[Persistent Matmul 教程](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)及固定源码的 [Hopper 入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/hopper/lib/Transforms/WarpSpecialization.cpp)继续比较。分工图中的生产消费关系可以复用，具体 warp 数、分区策略和指令协议应随目标重新追踪。
