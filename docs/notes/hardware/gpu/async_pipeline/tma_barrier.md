---
order: 3
title: Hopper TMA 的二维搬运与分代交接
---

# Hopper TMA 的二维搬运与分代交接

一张图像每行有 64 个有效的 16 位像素，却按 80 个像素的间距存储。两个 CTA 要从同一个位置各取一块 4 行 × 16 列的图像。上一章用每个线程的拷贝组搬运数据。这次只让一个线程提供左上角，Hopper 的 TMA 就能把整块送到两个目的地。于是有两个值得分开推的过程。硬件怎样从一个坐标找到四段不连续的数据？等待的消费者怎样知道这一次的四行已经到齐？

## 从全局行距到 shared 里的紧凑块

把全局图像定义成 16 行。tensor map 存全局基址、元素类型、形状、外层步长、传输块形状和布局选项。在这个二维例子中，CUDA Driver API 从变化最快的维度开始填数组。维度是 **{64,16} 个元素**，步长数组只有一个元素 **{160} 字节**，box 为 **{16,4} 个元素**，采样步长均为 1，关闭 interleave 和 swizzle。基址取满足 API 对齐要求的分配，shared 目的块按 128 B 对齐。[CUDA tensor map 的参数与对齐](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)

令本轮坐标为 (16,3)。全局偏移是 160y + 2x；紧凑目的偏移是 32(y−3) + 2(x−16)。逐行检查：

| 全局位置 | 起始字节偏移 | 本行搬入的字节 | 本地 shared 字节区间 |
|---|---:|---:|---|
| (16,3) | 512 | 32 | [0,32) |
| (16,4) | 672 | 32 | [32,64) |
| (16,5) | 832 | 32 | [64,96) |
| (16,6) | 992 | 32 | [96,128) |

因此像素 (21,4) 从全局偏移 682 到 shared 偏移 42。把四行当成全局一段连续的 128 B，只能读对首行。下一轮若改为 (16,7)，原来的 tensor map 可以继续使用，改变的是发起指令提供的坐标。若改变全局 pitch，即使左上角与 box 不变，也要更新对全局存储的描述。这里 shared 连续排布是本例选择的布局；后续矩阵消费者若要求 swizzle，写入者与读取者还要约定同一物理排列。

再让左上角移动到 (56,14)，仍请求 16 列 × 4 行。逻辑图像的最后有效列是 63，最后一行是 15，请求块左上方的 8 列 × 2 行落在原图右下角，能从源图像取到，合计 32 B。对本例普通整数 tiled load 的零填充，目的仍然有 128 B，其余 96 B 为零。尽管行距的 padding 在物理分配中可能确实存在，x=64 仍在 tensor map 定义的图像之外。坐标、逻辑 extent 和 stride 分别决定“在哪开始”“哪些元素有效”“有效元素去哪取”。把 extent 写成 80 会让算法把 padding 当像素读进来，即使程序完全没有越过已分配的 global 内存。[PTX 的 tensor 数据移动与边界](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-tiled-mode-oob-access)

### 从每线程地址换成一次张量请求

用上一章的 16 B 拷贝搬同一块 4×16 的 FP16 输入，可以分给 8 个 lane，每个 lane 搬半行。编号 i 的 lane 要分别算源偏移 `160×(3+i/2)+2×(16+8×(i%2))` 和目的偏移 `16i`（整除）。到 (56,14) 时，8 个半行中只有前两行的左半有效。软件得让对应 lane 取对地址，并确保另外六个半行在槽中得到零。即使编译器把几步地址计算合成一条 warp 指令，每个 lane 仍持有自己的地址或有效条件。

TMA 将重复使用的形状和步长放进 tensor map。发起线程这次只给出 (56,14) 和目的槽，搬运引擎按同一坐标规则完成逐行寻址和边缘填充。把图像 pitch 从 160 改到 192 B 再读 (21,4)，源偏移从 682 变到 810 B，紧凑目的仍是 42 B。若只改请求坐标而沿用旧 map，消费者等到的会是一块**已搬完、内容却错行**的数据。用硬件做这部分工作，省下了循环里表示地址和谓词的线程工作，同时要求 tile 形状、对齐、布局能用描述符表达。零散的索引若没有这样的规则，仍需由线程产生地址。[CUDA Driver API 的 tiled tensor map](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)

生产者还可以在写 shared 时按消费者的布局重排 16 B 段。对于 128 B 行宽，令 y 为局部行、x 为行内段号，TMA 用 `x XOR ((y+offset) mod 8)` 选择段，offset 由目的基址决定。切换输入槽而不改消费者，会不会取错第一段，取决于两个槽的相位是否相同。[两种写入者在 0x1080 的逐地址对照](../tensor_core/hopper_layout#同一基址上的两种写入者)

## 一代 barrier 的两个余额

<div class="source-figure">

![Hopper 将全局张量描述与本轮块坐标交给 TMA](../images/hopper-tma.jpg)

</div>

图中张量描述对应上一节不随每轮改变的行距等参数，坐标由发起线程针对当前块给出。接下来跟踪目的地旁边的通知对象。[NVIDIA Hopper 架构图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

先只给一个 CTA 送这 128 B。shared 中另放一个 8 字节对齐的 mbarrier。初始化指定每代期待 **一个参与者到达**；其余线程只等待并读取。发起者用 arrive.expect_tx 同时登记 128 个预期字节并完成自己的到达。TMA 指令指定通知哪个 barrier，传输完成时向它记 complete-tx。对本例的一代，账可以这样记。

| 时刻 | 尚缺的线程到达数 | 尚缺的传输字节 | 消费者可读 |
|---|---:|---:|---|
| 初始化 phase 0 | 1 | 0 | 否 |
| 发起者登记字节并到达 | 0 | 128 | 否 |
| TMA 完成并记账 | 0 | 0 | 等待本代成功后可读 |

第一个余额回答“负责本代到达的人都到过了吗”，第二个回答“已有多少承诺交付的字节尚欠着”。登记的是**整个目的 tile**，既不把全局两行之间的空白计入，也不乘上等待读取的线程数。若有两条独立的 64 B 请求共享本代、又规定两个参与者到达，第一次到达可一次登记 128 B。即便两次传输都先完成，只要第二个参与者还没到，这一代也不能结束。反过来，两人都到了、第二份传输仍在途，也不能读。[PTX mbarrier](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier)

这也给边缘块一个很直接的诊断。若 rank 0 为自己的那次完整 128 B 目的传输多登记了一份，预期 256 B 而实际只有 128 B，正常模型里的余额就会停在 128，等待者始终拿不到这一代的完成。应先检查“每个目的 barrier 登记了哪些请求”，再去怀疑图像越界。对上面的零填充块，记账的仍是 128 B 目的搬运，不能用有效源像素的 32 B 代替。若 tile 要送给 WGMMA，紧接着还会读到第三种描述：tensor map 指定从哪块 global 写到 shared，barrier 通知这一代何时写完，WGMMA 的操作数描述符指定怎样**解读已写入的 shared**。三者中任一个错误都能让矩阵内核失败，排查入口却不同。

## 同一个物理地址的下一次使用

消费者用 acquire 语义的 try_wait.parity 等待自己正在消费的那一代结束。初代传 0，下一代传 1，再下一代又传 0。每一代等待成功后才能据此读目的数据。把“等待哪一代”与“从哪个槽读”放在同一张时间线上：

```text
同一个槽 S，三次填充       第 0 次 (y=3)       第 1 次 (y=7)       第 2 次 (y=11)
TMA 生产者                送至 S              送至 S              送至 S
消费者等待的旧 parity      0 → 成功            1 → 成功            0 → 成功
普通线程                  读 S，各自写输出     读 S，各自写输出     读 S，各自写输出
下轮发起的前提             所有旧读者已归还     所有旧读者已归还
```

假定线程 17 还在读第 0 代，生产者刚看到 full 的等待成功，就把第 1 代送进 S。两个计数条件都得到了满足，线程 17 依然可能读到新值：full 只见证旧输入**已送达**。本例用所有参与者完成读取后的一次同步归还槽位。它还限制生产者超前程度，让等待者始终知道自己等待的是当前或刚结束的 phase。只记录一位 parity，却容许生产者独自绕过两代，会把不同的代混在一起。使用两个物理槽时，每个槽分别计代，例如逻辑轮 0 和 2 都进槽 0，对这个槽才是相邻两代。

## 两个 CTA 要的是同一份输入

现在把两个 block 编为 cluster 内 rank 0、1，在同一个 GPC 的 cluster 调度范围内协作。每个 CTA 各有自己的 shared，包括相同相对偏移处的 tile 和 full。两边先初始化并发布 barrier，再做 cluster 同步。每边一个参与者给本地 barrier 登记 **128 B** 并到达，两个 CTA 会合后仅 rank 0 的一个线程发起：

```ptx
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
    [destination], [tensor_map, {x, y}], [full], mask;
```

mask 的低两位取 1。TMA 将数据复制到两个 CTA 中相同相对偏移的位置，也将完成通知送到两边各自的 barrier。于是 rank 1 的线程等自己 shared 中的 full 即可读本地像素 (21,4)。如果它迟迟未完成初始化，rank 0 就先发多播，目标通知可能到达尚未准备好的 barrier。若 rank 1 已经等待成功但还没读完，又必须延后下一次向它的槽写入。[PTX 二维 TMA 与 multicast](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor)

| 两个 CTA 各需同一份 128 B | 发出的逻辑请求 | 数据实际存放位置 | 后续读取与归还 |
|---|---|---|---|
| 各搬一份 | 两个全局 tile 请求 | 两块本地 shared，共 256 B | 各等各的完成，再归还本地槽 |
| 一次 multicast | 一个请求，目的 mask 为 3 | 两块本地 shared，共 256 B | 各等本地通知，重用前协调所有目标 |
| rank 0 搬一次，rank 1 远程读 | 一个全局 tile 请求，外加 peer 的 DSMEM 读取 | rank 0 持有 128 B | 先确认 rank 0 就绪，最后一位远端读者用完以后才能覆盖或退出 |

逻辑请求数可以从程序数出来，实际 HBM 事务还受缓存影响。cluster 保证参与块能协同执行，不能替程序初始化 barrier、核对目标 mask 或延长已退出 CTA 的 shared 生命周期。上表前两行的结果在各自的本地地址上，第三行则让 rank 1 的读请求跨到另一个 CTA，数据沿哪条路移动已经改变。[Hopper thread block clusters](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#thread-block-clusters)

## 从一条实际指令检查协议

配套 CUDA 程序按上述三代、两目的 CTA 编写。CUDA 12.4 以 sm_90a 离线编译后，反汇编可见 `SYNCS.ARRIVE.TRANS64`、`UTMALDG.2D.MULTICAST` 和 `SYNCS.PHASECHK.TRANS64.TRYWAIT`。这三处分别对应登记、提交和等待。程序还在初始化后发布 barrier，并在各轮读完后让整个 cluster 会合。逐坐标核对和改变到达顺序的检查在 CPU 上执行，Hopper 上的数值与时间仍待设备验证。[CUDA 源码](../../../../../examples/hardware/gpu/async_pipeline/tma_multicast.cu) · [坐标与计数推演](../../../../../examples/hardware/gpu/async_pipeline/tma_tile.py)

把目的 mask 从 3 改成 1，rank 1 仍登记 128 B 并照旧等待。它会卡在本地 full，因为这轮没有传输向它记完成。若再换成 shared→global 的 TMA store，源槽何时可复用又成了写出方向的问题，应按该方向的 bulk group/read 等待规则追踪；上面这份用于全局搬入的 full 账本无法证明结果已写回全局。

## 从症状反推应检查哪一侧

设 rank 0 和 rank 1 都成功通过本代 full，但只有 rank 1 的输出把一整行变成另一行。先对照两边相同相对位置的 **shared 内容**。如果两块都等于预期，检查 rank 1 用的消费者行距或矩阵描述符；如果两块同样在第二行开始错，优先重算 tensor map 的全局 pitch。若只有 rank 1 一直等不到 full，比较目的 mask 与它登记的字节数。一个 wait 只能证明它所对应的事务已经交付，无法证明所描述的行距符合算法。

把两个 CTA 放进同一个 cluster，调度器须能把整组安排到同一 GPC 范围协同驻留；每个 CTA 仍各自占用 shared 和寄存器。即使两边只发一次多播，目的地仍是两份 128 B。改成 rank 0 保存唯一副本，rank 1 远程读则让 rank 0 的存储一直活到 rank 1 的最后读取。这时节省一份容量的代价出现在访问路径和退出时刻。按这两处分别计账，才能在一个真实卷积或 GEMM 中比较两种布局。

## 换一组条件

1. 同一 map 平移到 (56,15)。落在有效范围内的字节有多少？消费者该为多大的目的 tile 等待？
2. 两个 CTA 都要读，改成仅在 rank 0 放一个副本。rank 0 本地的矩阵操作用完后想立即覆盖源槽，还缺谁的消息？

<details><summary>核对推导</summary>

1. 剩一行八个 FP16，源有效 16 B，普通零填充路径仍交付 128 B 的目的块。按 16 B 登记会破坏本代的事务计数协议。
2. 还要覆盖 rank 1 对远端槽的最后一次读。若选择 multicast，每边持有各自副本，消费和回收可各自独立推进。

</details>
