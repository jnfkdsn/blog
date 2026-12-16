---
order: 4
title: SM100 的 TMEM 结果与双 CTA 分区
---

# SM100 的 TMEM 结果与双 CTA 分区

在 Hopper 上算完矩阵乘法，再给 D[9,5] 加一个 bias，最后几步很自然。参加 WGMMA 的 warpgroup 等待矩阵工作完成，warp 0 的 lane 6 就能在自己的累加寄存器里做加法。换到 Blackwell 的 SM100，矩阵工作同样已经完成，却可能没有任何一个线程能立即执行这次加法。**部分和已经存在，此时它住在 Tensor Memory（TMEM）里。** [Hopper 的累加器归属](./hopper_layout) · [SM100 数据通路概览](../blackwell)

如果接下来只想再做一轮乘加，矩阵单元可以直接更新那格 TMEM。如果想加 bias，普通线程就得把它取出。两种消费者读的是同一个 D，这个区别决定了内核该在哪里等、哪些 warp 要参与，以及后面是否还要搬一次数据。

## 1. 长寿命的累加器与单线程发起

先算一笔 Hopper 上的寄存器账。一条 `m64n256k16` WGMMA 更新 64×256 个 FP32，一共 64 KiB。128 个线程各保管 128 个 32 位累加寄存器。如果 K 有十几轮，第一轮结束时仍然交不出这批寄存器，下一轮要在原处继续累加。A、B 可以换 shared 槽，线程可以提前提交工作，D 却要陪着整条 K 循环。增大 N 提高了同一份 A 的复用，也把更多长寿命状态压到了参加发起的线程上。[Hopper 的输出布局与复用账](./hopper_layout)

SM100 把这份状态放进矩阵单元能直接读写的片上存储。对本文的 shared/shared 形式，发起者交出 A、B 的 shared 描述符、一份说明形状和类型的指令描述符，以及 D 的 TMEM 地址。下一轮换两份输入描述符，仍向同一处 D 累加。直到后处理（epilogue）真正需要某个结果，普通线程才为它付出寄存器。这给内核留下了新的分工余地。**当发起所需的信息能由一个线程给出时，另外三个 warp 可以有自己的工作，整个 warpgroup 也不必为发起而一直保有 D。** [CUTLASS 的 tcgen05 编程模型](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html)

以 4 个 warp 的 CTA 为例。内核先选定一个发起 warp，再在其中用 `elect.sync` 选一条活跃 lane 执行 `tcgen05.mma`。若省掉第一步，让四个 warp 各自 elect，每个 warp 都能选出一个线程，同一块输出就可能收到四次发起。另一方面，被谓词屏蔽的 31 条 lane 仍属于同一个调度单位。可利用的并行来自**其他 warp 可以独立准备下一槽输入，或处理上一块已经完成的输出**，而实际重叠还要有独立的工作、可用的槽和正确的通知。如果其余 warp 都在同一个 barrier 上等 D，单改发起粒度也不会给它们凭空添出工作。[PTX 发起粒度](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-issue-granularity)

## 2. D[9,5] 跨两轮 K 的一生

算一个单 CTA 的 128×16 输出块，输入为 FP16，累加为 FP32。沿 K 做两轮，每轮 16 项。沿用上一章前两轮的数据，让第 t 轮的 A[m,k] 等于 m+t+k，B[k,n] 仅在局部 k=n 时取 t+1。于是 D[9,5] 第一轮得到 (9+0+5)×1=14，第二轮再加 (9+1+5)×2=30。普通线程最终要写出的值是 14+30+bias，取 bias=1，结果应为 **45**。[上一章的输入与部分和](./wgmma_groups)

一个完整 warp 先申请 TMEM，硬件把基地址写回约定的 shared 位置，内核同步后分发这个地址。设本次返回首列 64。矩阵指令本身可以简写为下面四步，符号名表示操作数，两个 K 块都已就绪并占用不同的 shared 槽。

```text
发起线程  mma [D], A₀描述符, B₀描述符, idesc, 关闭旧D
同一线程  mma [D], A₁描述符, B₁描述符, idesc, 启用旧D
同一线程  commit 到 done                    // 两条矩阵工作完成后贡献一次到达
读者 warp  等待 done 本代完成，按 PTX 规则排序，再从 D 的所属行组发起读取
```

这里连续发两条有一个重要前提。两条指令的 CTA group、累加器地址与形状一致，由同一线程依次发起，PTX 为这对矩阵操作保证对同一累加器的读写顺序。第二条能读到第一条的 14，普通线程无需先把它读出来。若每次 K 都立即等待，数学结果仍正确，只是平白加了串行交接。反过来，若输入仅有一个槽，生产者又想在 K₀ 仍可能被读取时覆盖它，就必须给槽的最后一次使用安排单独的完成条件。[PTX 的流水配对与同步示例](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model)

![矩阵单元在同一格中把 14 更新为 44，读者等矩阵通知，再等集体读完成才加 bias](./tmem-lifetime.svg)

图里有两次容易混淆的等待。第一次保护 **TMEM 中的源数据**。发起者向初始期望到达数为 1 的 done 提交一次完成通知。读者成功等待本代，按规范的典型排程执行 `tcgen05.fence::after_thread_sync`，随后可从矩阵单元写完的格中发起 `tcgen05.ld`。第二次保护 **读者自己的目的寄存器**。这个 load 由 warp 集体发出，返回的寄存器仍有未完成的写入。直到 `tcgen05.wait::ld`，普通加法才可使用读回的值。把第一次等待删掉可能取走旧部分和，把第二次删掉则连本次 load 的寄存器结果何时可用都失去了保证。[PTX 的规范同步模式](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model)

## 3. 一格、一个行组和一次全局写回

要找到那次加法究竟由谁做，可以在纸上画一张表。SM100 每个 SM 的 TMEM 有 128 条称为 lane 的行、512 列，每格 32 bit，共 256 KiB。普通 `alloc` 按整列申请，一列贯穿全部 128 行，申请列数按 32、64、128、256、512 取值。在本例全高 M=128、每个 FP32 占一格的 D 排布下，矩阵行 m 对应 TMEM 行 m，矩阵列 n 放在首列 P+n。因此 D[9,5] 的格地址是 **(9 << 16) | (64+5) = 0x00090045**。低位增加 1 就是挪一列。[PTX 的 TMEM 寻址与分配](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)

谁能取这格？对本文 SM100 的普通 `tcgen05.ld/st`，一个 warpgroup 内的 warp 0、1、2、3 分别能接触 TMEM 行 0…31、32…63、64…95、96…127，每个都能沿自己的行组访问所有已分配列。这个限制把大块按行交给四个 warp 并行搬出，也把代价留给想以其他方式切分后处理的程序。在同一 CTA 的另一个 warpgroup，组内编号相同的 warp 也有相同的行组资格。固定行组让一个基址就能表达整次 warp 读，也要求跨行组的消费者另行重排。PTX 公布了访问约束，内部交换网络的拓扑无法从行号反推。[PTX 的行组访问限制](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions)

选最容易手算的读形状 `.32x32b.x1`。32 个线程给出**相同的行组基址**，各得一个字。下面三行是同一个值的三个位置。

| D[9,5] 所在的位置 | 坐标或地址 | 谁使用它 |
|---|---|---|
| TMEM 单格 | 行 9，列 69，格地址 `0x00090045` | 矩阵单元在这里把 14 更新到 44 |
| Warp 集体读 | warp 0 的统一基址 `0x00000045` | lane 9 收到这一格，等待读回完成后加 1 |
| 行主序 FP32 输出 | 输出基址 + 4×(9×16+5) = **596 B** | 本排程由同一 lane 将 45 写回 |

换到 D[41,5]，列号未动，集体读基址变成 `0x00200045`。这次要由 warp 1 执行，接收者仍是它的 lane 9。给 warp 0 换一个地址，无法改变它在 warpgroup 中的行组资格。对整个 128×16 块，四个 warp 各读 16 次 x1 才能搬完 8 KiB。换用更大的读形状可以减少指令数，同时让每条线程一下子接到更多结果。稍后的真实内核就做了这个选择。[PTX 的 32×32b 数据移动形状](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-matrix-fragments-shape-3232b)

<details><summary>扩大 N 时，指令形状和 TMEM 预算如何一起变化？</summary>

取 dense `kind::f16`，A、B 均为 K-major FP16，D 为 FP32，不转置、不取负。32 位 idesc 中 bits 4…5 取 1 表示 FP32，bits 17…22 装 N/8，bits 24…28 装 M/16，本例其余位均为零。对 M=128、N=16，得到 `(8 << 24) | (2 << 17) | (1 << 4) = 0x08040010`。矩阵目的地址、两份输入描述符与是否累加旧 D 都另作操作数。

| 输出形状 | idesc | 有效结果 | 为这一块单独分配 |
|---|---|---:|---:|
| 128×16 | `0x08040010` | 8 KiB | 32 列，16 KiB |
| 128×32 | `0x08080010` | 16 KiB | 32 列，16 KiB |
| 128×40 | `0x080a0010` | 20 KiB | 64 列，32 KiB |

所以从 16 列扩到 32 列能用上原分配的空位，再加 8 列才跨过分配台阶。也可以把两份 16 列的 D 排在同一分配中，此时要让两者都完成最后一次访问，再整体回收。交回 allocation permit 表示让出继续申请的资格，释放已占用的列另由 `dealloc` 完成。[PTX 指令描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instruction-descriptor) · [CUTLASS 的字段构造](https://github.com/NVIDIA/cutlass/blob/v4.5.2/include/cute/arch/mma_sm100_desc.hpp)

</details>

## 4. 为什么 Triton 把已经读到手的值又搬了一次

来看一份真的要做写回布局选择的内核。Triton 用 4 个 warp 计算 64×64 的 FP32 输出，沿 K=256 循环，最终用行主序写全局内存。与上节手算的 128 行不同，它申请了 64 列 TMEM，采用 `16x32bx2.x32` 读形状，每条线程取得 32 个字。可以从 TTGIR 中连续读到 `ttng.tmem_load → ttg.convert_layout → tt.store`。第一次读已经拿到正确数值，为什么中间还值得多做一次转换？[完整 TTGIR](../../../../../examples/triton/results/warp_specialization/sm100_ordinary/kernel.ttgir) · [单 CTA 的 PTX](../../../../../examples/triton/results/warp_specialization/sm100_ordinary/kernel.ptx)

读出布局把 64 行分成四段，每个 warp 持有 16 行。lane 0…15 各占一行的左 32 列，lane 16…31 取同一批行的右 32 列。于是 D[17,5] 出现在 **warp 1、lane 1 的第 5 号字**。这里的第 17 行指逻辑矩阵行。M=64 的布局和读形状一起决定它如何分布，硬套上一节全高面板的公式会找错人。

写布局则让一个 warp 每次负责两行，每条线程写四个相邻 FP32。warp 0 先写行 0、1，下一批是 8、9，再下一批是 16、17。在行 17 中，lane 16 管列 0…3，**lane 17** 管列 4…7。D[17,5] 因而要从 warp 1 的 lane 1 换到 warp 0 的 lane 17。一条 warp 内的 shuffle 到不了对面的 warp。在这份 PTX 中，线程把结果写进 shared，同步后用 `ldmatrix` 按新归属取回。枚举全块 4,096 个输出，有 **3,072 个换了 warp**。[两种布局的坐标与地址复算](../../../../../examples/hardware/gpu/tensor_core/tmem_ownership.py)

![同一 warp 的两种 v4 写回，一种铺满两行，另一种分散在十六行的左右两半](./tmem-store-sectors.svg)

代价是否值得，可以保持矩阵循环、读形状和行主序输出完全相同，仅更换 TTGIR 里最终写出用的 blocked 布局。原版让每条线程连续持有 4 列，第二版让它沿用读回的连续 32 列，每条全局写指令仍只交付其中的 4 列。两版都离线编译到 `sm_100a`，都生成八条静态 `st.global.v4.b32`。下面以 32 B 对齐的输出基址计算，表中 sector 是每条 warp 写指令触及的 32 B 地址段。

| 64×64 FP32 输出 | 按行重排后写 | 原读者直接写 |
|---|---:|---:|
| `wait::ld` 到首条全局写之间的 PTX | 8 条向量 shared 写、8 条 `ldmatrix`、7 条 `bar.sync` | 三者均为 0 |
| warp 0 第一条写指令，交付 32×16 B | 2 行，每行 8 个 sector，共 **16** | 16 行，每行 2 个 sector，共 **32** |
| 四个 warp、每个八条写，逐指令累加 | 512 次 sector 覆盖 | 1,024 次 sector 覆盖 |
| 整块输出覆盖的不同 sector | 512 | 512 |

图右侧在每个触及的 sector 中只写 16 B，后续指令才写另一半。图左侧把相邻两个线程的 16 B 接在一起，一次就填满 32 B。两版各有一笔开销。一个在 CTA 内交换数据并同步，另一个增加逐条写指令覆盖的 sector 数。二者写出的有用数据都是 16 KiB。离线反汇编也能在重排版看到 `STS.128` 和 `LDSM.16.M88.4`。这能确认重排落到了机器指令。哪版更快、实际到显存多少字节，仍需 SM100 上相同条件的计时与计数。[保留原读者的完整 PTX](../../../../../examples/hardware/gpu/tensor_core/tmem_reader_store.ptx) · [单 CTA 编译输入与配置](../../../../../examples/triton/results/warp_specialization/report.json) · [sector 的计算口径](../microarch/global_access)

## 5. 两个 CTA 协作时，远端的半份 B 去了哪里

把输出扩大到 256×256，一轮 K 仍取 16。先让两个独立 CTA 分别算上、下 128 行。A 很好分，每边读自己的 128×16 个 FP16。问题在 B。无论哪边都要算完 256 列，各要准备完整的 16×256 个 FP16。两边合计要在 shared 中准备 **8 KiB 的 A 和 16 KiB 的 B**，而数学上 B 一共只有 8 KiB。

SM100 的 `cta_group::2` 允许同一 cluster 内 rank 最低位不同的一对 CTA 合作执行**一条**矩阵操作。取 rank 0、1，采用如下分区。A 按 M 分，B 按 N 分，结果按 M 留在两边各自的 TMEM。于是每个 CTA 的本地 B 减到 4 KiB，两个 CTA 合计只需准备 16 KiB 输入。按一次乘加计两次浮点运算，两种排程都做 2×256×256×16 FLOP，按本轮准备的面板计，输入复用从约 85.3 提高到 128 FLOP/B。这个分母衡量的是面板副本。原排程读同一份 B 可能命中 L2，不能把省下的 8 KiB 一律算成 HBM 流量。[CUTLASS 单、双 CTA 分区](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html#partitioning-tensors) · [PTX 的 CTA pair](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-cta-pair)

![A 按行分、B 按列分，但每份本地 D 都用到两边的 B](../images/two-cta-panels.svg)

让 B 中只有 B[2,133]=3 非零，再取 A[9,2]=7、A[137,2]=−4。B[2,133] 在 rank 1 的 shared 中，局部列是 5。rank 0 的 D[9,133] 应得 **21**，rank 1 的 D[137,133] 应得 **−12**。如果每边只用本地 A 和本地 B 做一次普通矩阵乘，rank 0 连第 133 列都没有，算不出 21。这就是双 CTA 矩阵路径需要提供的跨边供数能力。在 NVIDIA 公布的双 SM 分区图中，两边的 Tensor Core 都需要本地与对端供给的半份 B。软件交给双 CTA 指令两份输入描述符，无需为那个 21 显式写一条 peer load 再复制半份 B。结果仍分开存。若两边首列都为 0，这两个 D 各自在本地 lane 9、列 133，甚至格地址都同为 `0x00090085`。区分它们还要说清是哪一个 CTA 的 TMEM。[NVIDIA 的双 SM MMA 分区图，第 8 页](https://semianalysis.com/wp-content/uploads/2025/03/The-Present-and-Future-of-CUTLASS-Tensor-Core-Programming-Vijay-Thakkar.pdf#page=8)

合作的代价也能用 21 来解释。rank 0 已搬完自己的 A 和 B 时，对端若还欠 B[2,133]，整条矩阵操作仍不能发起。下面是一份完整的 Gluon 双 CTA 内核为**同样的 256×256×16** 形状离线生成的关键顺序。保留操作和实际常量，省去地址计算与谓词寄存器名。[Gluon 原函数](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/tutorials/gluon/14-multicta.py#L362-L399) · [完整双 CTA PTX](../../../../../examples/hardware/gpu/tensor_core/two_cta_tile.ptx)

```text
两个 CTA 各出一个 warp    alloc.cta_group::2，256 列
两边准备 A、B             各登记 8192 B，TMA 的完成计入输入 barrier
rank 0 的指定 warp        等两边输入就绪，elect 出一个线程
该线程                    mma.cta_group::2 [D], descA, descB, 0x10410010, false
                          commit.cta_group::2 ... multicast，mask = 0b11
每边的读者 warp           等本地完成通知，四次 32x32b.x64 读出本地 D，wait::ld
每边的 epilogue           转为 FP16，写入本地 shared，再由 TMA 写回输出
两个 CTA                  同步，成对 dealloc 256 列
```

这里有三处值得对着数字读。第一，8192 B 正好是**每边**的 A 与 B 各 4096 B。发起者要看见两边的输入都已到达。第二，idesc 的 M=256、N=256 及 FP32 累加给出 `0x10400010`，真实内核的 B 沿 N 连续，又设置 bit 16，得到 **`0x10410010`**。选择双 CTA 的是指令上的 `cta_group::2`。第三，mask=3 把矩阵完成通知送给 rank 0 和 1，各自可以在本地取结果。每边 4 个 warp、每个 warp 32 条线程、每条线程四次各取 64 个字，合计 4×32×4×64 个 FP32，恰好是本地 128×256 半块。跨 K 保留的 D 可以一直放在 TMEM，但一次读出这么宽的片段，寄存器压力会集中出现在 epilogue，这也是可以分片读取、分片消费的地方。只有在最后一次 TMEM 访问已收束后，两个 CTA 的规定 warp 才能一起回收这份分配。[PTX 指令描述符与矩阵操作](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instruction-descriptor) · [完整双 CTA PTX](../../../../../examples/hardware/gpu/tensor_core/two_cta_tile.ptx)

若在完整 PTX 里找这次交接，最短的线索是这三个操作数。两条指令受同一个选举谓词保护，矩阵目的地址和完成通知的地址则各有所指。

```text
@%p20 tcgen05.mma.cta_group::2.kind::f16 [ %r453 + 0 ], %rd6, %rd7, %r27, %p19;
mov.b16 %rs1, 3;
@%p20 tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r32], %rs1;
```

`%r453` 指向给这次乘加分配的 TMEM，`%r32` 指向完成 barrier，`%rs1` 选择收到通知的 CTA。最后要做 bias 的读者在第二个地址等，在第一个地址取数据。这个完整内核实际选择转换成 FP16 后经 shared 写回，和开头直接做 bias 的教学排程可以在同一处分岔。[双 CTA PTX](../../../../../examples/hardware/gpu/tensor_core/two_cta_tile.ptx)

同一个内核的目标反汇编依次出现 `UTMALDG.2D.2CTA`、`UTCHMMA.2CTA`、`UTCBAR.2CTA.MULTICAST` 和 `LDTM.x64`。这把远端 B 的协作、D 的本地归属和最后的读回连到了同一份机器代码。这里核对了分区、数值模型和离线目标指令。两个 SM 间的布线、传输周期与实际加速比不在这些证据的可见范围内。

## 换一组条件

1. 单 CTA 的 128×16 块仍按 `.32x32b.x1` 读。后处理希望 warp 0 处理第 41 行、warp 1 处理第 9 行。把两个 warp 的 load 基址互换，最先出问题的是哪一步？怎样实现这个后处理？
2. 64×64 写回例里，如果输出值只需交给本 CTA 的下一步逐元素计算，消费者能接受原读者的布局，还值得为它做同样的 shared 重排吗？哪一行账目发生了变化？
3. 双 CTA 例里，rank 1 晚到的是 B 的右半。rank 0 能否先自行发出原来的双 CTA 指令，只算上半 D 的左半列？等矩阵完成后，假设 rank 0 仍在读 D，rank 1 想复用 B 的输入槽和回收 TMEM，各要等到哪里？

<details><summary>展开推导</summary>

1. 第 41 行的行组基址是 `0x00200045`，warp 0 在本 warpgroup 只获准读取行 0…31。违规发生在发出集体 load 时，比 `wait::ld` 和 bias 都早。可以由 warp 1 合法地读第 41 行、warp 0 读第 9 行，读完在 shared 中交换并同步。如果计算允许改分工，让合法读者就地做 bias 更省事。
2. 逐元素消费者若接收同一个线程手里的值，就没有为了合并全局写而重排的收益。原来的 16 对 32 个 sector 属于全局写指令，这条指令在新问题里已经不存在。数据在普通寄存器里继续使用即可。若下一步改为跨行归约，则要重新看哪些线程需要彼此的值。
3. 原指令承诺完整的 256×256 块，所需输入包括对端右半 B。若要提前算左半，需另选合法形状、输入分区与同步方案。一旦双 CTA 矩阵工作完成，且没有其他消费者，rank 1 就可复用这一轮 B 的 shared 槽。此时 rank 0 尚未读完的 D 位于另一种存储中。回收成对的 TMEM 分配则仍要等两边最后的访问完成并按协议协作。

</details>
