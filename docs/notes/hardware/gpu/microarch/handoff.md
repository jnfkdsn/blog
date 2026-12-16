---
order: 5
title: 从 warp 归约到跨线程的数据交接
---

# 从 warp 归约到跨线程的数据交接

一个 block 对一行数求和，结果写到显存。现在只改最后一步，让每个线程用行和归一化自己手上的元素。加法的项、次序、行和的数值都可以完全相同，第二个 kernel 却还需要一次跨 warp 的交接。差别在结果的**消费者**：原先只需一个线程持有总和，现在每个有效线程都要读它。

要检查一段并行代码，可以先为一个值标出它在哪里、谁写、谁读、读者凭什么知道它已经就绪。沿着行和走一遍，会遇到三种不同的边界：同一 warp 的寄存器交换、不同 warp 对同一块 shared 的读写，以及更大范围或不同访问通路之间的发布。

## 从 128 个输入到四个部分和

一个 CTA 启动 128 个线程，分成四个 warp。线程 t 持有 `x[t]=t+1`。每个 warp 先在寄存器里归约。对于 32 个完整参与的 lane，下降步长 16、8、4、2、1，每步让 lane 读取指定邻居在**本步开始前**持有的部分和，再加到自己手上。

```cpp
for (int d = 16; d != 0; d >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, d);
```

以第一个 warp 的 lane 0 为例。第一步从 lane 16 取得 17，得到 18；下一步从 lane 8 取来的已经是 9+25=34，合起来为 52。继续下去，每一步都合并两组互不重叠的输入，最后 lane 0 持有 1…32 的和 528。其他目的 lane 的值不一定覆盖全部输入。四个 lane 0 分别是线程 0、32、64、96，它们有相同的局部职责，却没有一个能用 warp shuffle 直接读到另一个 warp 的寄存器。[CUDA 的 shuffle 参与条件与数据来源](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#warp-shuffle-functions)

| 生产者 | 寄存器中覆盖的输入 | 写入 shared | 数值 |
|---|---|---|---:|
| warp 0 的 lane 0 | 1…32 | part[0] | 528 |
| warp 1 的 lane 0 | 33…64 | part[1] | 1552 |
| warp 2 的 lane 0 | 65…96 | part[2] | 2576 |
| warp 3 的 lane 0 | 97…128 | part[3] | 3600 |

接下来让 warp 0 的 lane 0…3 分别读取四个槽，其余 lane 提供加法单位元 0，再做一次相同的归约。这样只在 shared 中交换四个数。问题出在**何时读**：warp 0 和 warp 3 没有固定的执行先后，即使启动在同一个 CTA，前者也可能先到。四个生产者写入后，全块执行一次 `__syncthreads()`，然后 warp 0 才能读取四份部分和。这个屏障同时约束参与者的进度和相应内存访问的可见性；仅仅知道 `part[3]` 的地址无法建立这条边。[CUDA 对 block 屏障的约定](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#synchronization-functions)

## 只改变消费者

此时线程 0 手上是 8256。若只需写 `sums[row]`，它一次写出就完成了任务，其他 warp 不用再等。若要计算每个 `x[t]/8256`，warp 0 完成的算术没有改变，却多了下列数据路径：

```text
warp 1、2、3 的部分和 ─┐
warp 0 的部分和 ──────┴→ part[0…3] → 全 CTA 屏障 → warp 0 归约
                                                ↓
                                      线程 0 写 total_shared
                                                ↓
                                          全 CTA 屏障
                                                ↓
                                 各 warp 读同一总和，处理各自的 x
```

第二个屏障要放在 `if (warp == 0)` 的外面。各线程需保证总和的写入在自己读取之前；也要让其他 warp 能到达同一个会合点。生产者写一个独立的 `total_shared` 槽，使第一次归约所需的四个输入与第二次广播容易区分。改成复用某个槽时，还得确认它原有的最后一个读者已经读完，这与双缓冲里的归还条件完全一样。

## 尾部有 101 个数时，谁参加同步

第 4 个 warp 里只有 lane 0…4 对应真实像素，值为 97…101。正确的数学结果是前三份部分和不变，第四份变为 495，总和为 5151。实现中仍然启动 128 个线程，只把读取条件写成 `v = t < 101 ? x[t] : 0`。全 warp 参与 shuffle，全 CTA 参与屏障。算出总和之后，写回归一化像素时才再次用范围条件屏蔽无效线程。

若把范围判断移到整个归约的外面，原来写死的全 warp 掩码和跨 warp 屏障就要重新审查。同步 shuffle 的 mask 指出参与的 lane，每个调用线程自身以及它要读取的来源都要按该操作的契约参与。即使专门给最后一个 warp 写出只含低五位的 mask，照搬步长 16 的归约仍可能读到未参与的源 lane，其返回值不能用于求和。独立线程调度也使“程序计数器差不多走到这里了”无法代替指定的同步。补单位元的实现让数学有效范围与协作范围可以各自明确。[CUDA 对 Independent Thread Scheduling 的说明](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#simt-architecture)

在 RTX 4060 Laptop 上，把归约与归一化分别编译成 sm_89 函数，前者的 SASS 有一处 CTA `BAR.SYNC`，后者有两处。两个函数均保留 warp 内下降 shuffle。测试取长度 0、1、31、32、33、101、128，每个长度各用一行递增值和 128 行单点为 1 的输入。把 1 移到每一列，能查出哪个贡献被漏掉或重复；还逐项检查尾部未写位置。空行输出和为零，算归一化时对和为零的行约定输出零。[两个 CUDA 实现及数值核对](../../../../../examples/hardware/gpu/microarch/row_handoff.cu)

## 从 CTA 屏障到发布一个标志

把生产者和消费者移到同一设备的不同 CTA，shared 槽和 block 屏障的作用范围就不够了。设两个 CTA 交换一份 global payload 和一个初值为 0 的 atomic flag，这一代只发布一次。消费者只在读到 1 时取数据。正确的协议需要连接四个事件：

```text
生产者写 payload → 以 release 存 flag=1
                            ↓ 消费者的 acquire 读到了这次发布的 1
                   消费者读 flag → 消费者读 payload
```

前后的箭头固定各自线程里哪些访问受发布、获取约束。中间的箭头要求操作的作用域覆盖对方，且 acquire 确实读到相应的 release。比如在 CUDA 中让 flag 使用 device scope 的 atomic，两侧对同一对象分别做 release store、acquire load。当这些条件成立时，消费者读取的是已发布的 payload。若先发布 flag 再写 payload，写就落到了发布边界之外。若把两侧缩成 CTA scope，也没有覆盖另一 CTA。两种错误都丢失了对普通数据读写先后的保证；一次测试碰巧读到新值，不能证明这个交接始终成立。实际跨块调度还须保证生产者有机会运行，忙等着的 block 可能占满驻留资源。[PTX 的作用域、同步与内存模型](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)

如果把这条协议落到代码里，容易漏掉的是消费者的**条件读**。下面两段分别在各自 CTA 的一个指定线程中执行，flag 是正确对齐、预先清零的设备内存对象；payload 在这一代只有一个生产者写入。

```cpp
cuda::atomic_ref<int, cuda::thread_scope_device> ready(*flag);
if (is_producer) {
    *payload = 8256;
    ready.store(1, cuda::memory_order_release);
} else if (ready.load(cuda::memory_order_acquire) == 1) {
    use(*payload);
}
```

消费者若读到 0，这一次尝试就还没有取得数据，可以退出并由后续工作重试。若读到发布的 1，即使生产者后来早已退出，消费者也可以依约读出 8256。现在让生产者再发布下一行，仍把同一个 flag 从 1 写成 1：读者可能观察到**上一代**的 1。若还要复用 payload，需要能辨别代次，并让生产者知道上一代读者已经用完。把作用域放大到整个设备解决不了这一次覆盖。现实的调度还需保证两个 CTA 有机会推进，例中的一次尝试没有引入跨 CTA 自旋。

前面的 warp mask 只说明哪些 lane 参加一次交换。device scope 说明哪些执行者之间可能建立内存顺序。二者都涉及“谁”，所约束的事件却不同。

## 消费者换了一条访问通路

最后只换消费者的**访问方式**。假设 CTA 中多个普通线程用 shared store 填好一个 tile，打算让 Hopper 的异步搬运单元从 shared 读它并写出到 global。普通 shared 指令通过 PTX 的 generic proxy 访问，某些异步操作通过 async proxy 访问。proxy 在这里表示内存模型区分的访问通路；两个访问使用同一个地址，并不自动给出它们之间需要的排序。

这个方向上的典型交接是：各写者完成普通写并执行相应的 `fence.proxy.async.shared::cta`，然后全 CTA 会合，指定线程才发起从 shared 读取的异步搬运。前一道 fence 处理普通写与异步访问之间的顺序，CTA 会合收齐不同写者的进度。删掉前者只留下线程间会合，仍缺少跨 proxy 的那条边；发起后想覆盖源 shared，还要等相应异步读取完成。换成 global→shared 的 TMA，程序则要使用该形式的完成通知让消费者知道输入已经到达。方向、地址空间与具体指令决定该等待哪种事件。[CUDA 对异步操作、代理和 bulk copy 的说明](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#asynchronous-data-copies-using-tensor-memory-access-tma)

### 从一条实际的 TMA store 倒推两次交接

在一份 Triton 双 CTA 矩阵内核的尾部，各 warp 已经把自己持有的结果转成 FP16。普通线程先用 `st.shared::cta.v4.b32` 写各自的片段，随后有如下几条实际 PTX，省去了计算地址的指令。[完整输出内核](../../../../../examples/hardware/gpu/tensor_core/two_cta_tile.ptx)

```text
fence.proxy.async.shared::cta
bar.sync 0
elect.sync … | %p22, -1
@%p22 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group …
cp.async.bulk.commit_group
```

沿任意一个**没有被 elect 选中**的写者看。它没有发 TMA 指令，却仍然要参加前两步：它刚写的那些值也要被 async 通路观察到，发起者还需知道其他写者都走到了交接点。只让被选中的线程替大家执行 fence，漏掉了其他线程自己的写；只让每个写者执行 fence 再径直往下走，则发起者可能在另一 warp 尚未写完时启动搬运。设备能让普通计算与搬运各自推进，程序为同一地址换使用者时便要补上这两条先后关系。

如果把那段 epilogue 放进循环，下一轮还要覆写同一 shared 槽。此时等待目标又变了：发起线程可用适当的 `cp.async.bulk.wait_group.read 0` 等待本线程已提交组完成对源的读取，再把可覆盖的消息交给各写者。此刻是否准许另一个 CTA 读全局输出，还涉及目的写入完成与向那个消费者发布。按“谁将碰哪个地址”选等待，比见到 `commit` 就宣布整份工作完成更可靠。[PTX bulk 异步组](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group)

描述符自身也可能有交接。若运行时用 generic 通路更新 GPU 内存中的 tensor map，另一端接下来要通过 tensormap 通路使用这份描述符，PTX 给出了 `fence.proxy.tensormap::generic.release.gpu` 和对指定描述符地址、128 B 范围的 `acquire.gpu` 等形式。中间仍要有符合协议的发布与观察顺序。它们处理的是**描述符的新内容**，之前的异步完成通知处理的是**输入 tile 的数据**。跟着地址和访问者各走一次，就能判断一条 fence 或一份通知究竟保护哪件事。[PTX 的 proxy fence 与 tensor map 示例](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)

## 换一组交接条件

1. 输入改为有符号整数，归约操作改成最大值，行末有效数全是负数。沿用求和代码的补零会在哪一级第一次改变统计量？应该换成什么单位元？
2. 只让 warp 2 归一化并写出自己的 32 个位置。指出第二阶段仍有哪些线程必须遵守现有 CTA 屏障；若要减少参与者，必须重新设计哪次同步？
3. TMA 使用了新描述符，尚未报告传输入槽完成。此时消费者已知道新 stride，能否读取目标 shared 中的新一代输入？在事件图上标出还缺的那条边。

<details><summary>核对推导</summary>

1. 非满 warp 的 max 可能先在寄存器归约中被填入的 0 抬高。对有符号整数应取该类型的最小值，仍让全部 lane 参与。
2. 现有第二次 CTA 屏障要求整个 CTA 遵守同一会合协议。只改写回谓词就够了。若要缩小会合范围，还得给产生总和的线程与 warp 2 建立新的、有明确参与者的发布和获取关系。
3. stride 已发布，只保证本轮知道该去哪里取。消费者仍要成功等待**本代输入**的 TMA 完成通知，才可开始从目的 shared 读取。

</details>
