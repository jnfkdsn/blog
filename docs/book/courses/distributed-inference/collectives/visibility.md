---
description: 沿 vLLM 两阶段内核的临时下标、线程块屏障和远端信号追踪一条写后读依赖。
keywords: 跨设备同步、线程块屏障、跨设备可见性、CUDA 线程块、release、acquire、vLLM
updated: 2026-12-31
pageClass: compact-tables
---

<script setup>
import SignalOrder from "./SignalOrder.vue"
</script>

# 跨卡归约中，哪个线程可以读取临时结果

[两阶段归约](./direct.md)把一份结果写到各卡的临时区，再由每张卡读齐。两段都在同一个内核里，没有可以插入 CUDA 流事件的两次启动。假设 GPU 0 上一个线程刚写完自己的值，GPU 1 上哪个线程能安全地读取它？

答案藏在两处容易分开阅读的代码中。一处计算临时数组的下标，另一处决定同步信号发给谁。

## 先算负责同一偏移的线程

看[第一段与第二段的循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_all_reduce.cuh#L34-L76)。设每个线程块有 $b$ 个线程，共 $g$ 个块。用 $t$ 表示把块号和块内线程号展平后的线程编号。线程每次跨过 $S=gb$ 个位置。

第一段负责本卡分片，起点是 `start`。它处理的全局下标为 $start+t+kS$，写到临时区时先减去 `start`。因此临时区偏移为

$$
q=t+kS.
$$

第二段循环的起始下标恰好是 $t$，步长也是 $S$。它从每个来源的临时区读偏移 $q$，再加上**来源分片**的起点，才得到输出下标。只要各卡使用相同的网格和块形状，对同一偏移，生产与消费的线程编号都等于 $q\bmod S$。

取一个已经进入自定义路径的四卡全连接算例，每秩输入 1.5 MiB。按 16 字节一组，共 98,304 组，每卡第一段负责 24,576 组。用 NVIDIA 分支[默认的 36 块上限](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_collective_common.cuh#L34-L40)和[每块 512 线程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_all_reduce.cuh#L239-L270)，实际取 36 块，步长为 18,432。

临时偏移 18,508 落在分片内，减去一步正好得到 76。也就是说，线程 76 在第二次循环负责它，属于块 0。若只在第二段把这项读取改给线程 588，地址计算可以依旧完全正确，读取却归到了块 1。

## 信号以线程块为单位配对

再看 NVIDIA 路径的 [`barrier_at_end`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_collective_common.cuh#L219-L244)。这一次取默认的非最终同步分支。按先后顺序跟一个值。

1. 生产线程写本卡临时区。块内线程在 `__syncthreads()` 会合。负责通知对端的少数线程不能在同块写者抵达之前越过这里。
2. 这些线程按对端编号分工，向对方的信号槽写入本轮计数。槽位带有 `blockIdx.x` 和来源秩。接收端等的是相同块号的对端信号。
3. 对这次中间交接，[计算能力 7.0 及以上的编译分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_collective_common.cuh#L160-L182)用系统范围的 release 写发布先前操作，用 acquire 读观察匹配的计数。收到信号后还有一次块内同步。普通消费线程通过这个会合点再去读远端临时值。

## 把一次写和一次读连起来

把 GPU 编号取成组内秩。先看块 0，只跟踪 GPU 0 向 GPU 1 发出的一次通知。源码用 `threadIdx.x` 选对端，所以 GPU 0 的块内线程 1 负责通知 GPU 1。它写入 **GPU 1 上的信号槽** `end[0][0]`，两个下标依次是块号和来源秩。GPU 1 中检查来源 0 的是块内线程 0。真正要读数据的线程 76 不必自己轮询信号。

<SignalOrder />

切到线程 588。它的块内编号仍是 76，块号却是 1。考虑下面一种允许的执行次序。令 GPU 0 的块 0 尚未写出那项数据，而各卡的块 1 都已到达中间屏障。GPU 1 的块 1 能从 `end[1][0]` 读到正确的计数，完成会合，接着读取 GPU 0 的偏移 18,508。此时它可能取到旧值。**所有信号都按约定送到了，缺的是从块 0 的写者通往块 1 的读者的那条依赖。**

## 相同线程号是实现保留的充分条件

[源码注释](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_all_reduce.cuh#L61-L65)特别要求两段保持相同的 `tid`。图中线程 77 是用来分析这条要求的假设改动。按 [PTX 的内存同步与因果顺序](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-synchronization)，同块屏障、对同一槽的系统范围发布与获取、接收块的屏障可以依次建立先后关系。只看这次中间结果的读取，线程 77 也参加了接收块的会合。若它在会合后读同一地址，写入仍先于读取。若要真的修改内核，还必须重排其余工作，避免重复写或漏写输出。

源码让两段用同一个 $t$，从而保留相同块号和块内位置。负责发送信号的却未必是写这份数据的那个线程。块内两次会合在证明中都起作用。不要把“相同编号”误当成 CUDA 自动提供的跨卡规则，也不能把这种逐块协议当成整个网格已经会合。

## 同一个计数槽为什么不能连用两次

启动处的 [`barrier_at_start`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_collective_common.cuh#L198-L217)和这里的任务也不同。进入归约内核之前就应排好本地输入生产的依赖。开始处要协调各参与者到达，中间交接却必须让内核刚写出的内容对另一设备可读。用一个“同步”概括这两件事，很容易删掉第二段真正需要的内存顺序。

再看[两套信号槽](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/custom_collective_common.cuh#L52-L62)。设两边都已经向对方发了计数 1。快的一边先读到了 1，可以开始计算。慢的一边还没来得及读。如果快的一边完成这一小片工作后把同一槽改写为 2，慢的一边此后一直等“等于 1”就有可能再也等不到。把开始和结束分开存放，正是为了让这两次通知不会互相覆盖。即便两端写入的数本身都正确，复用信号槽也要等到上一次读取完成。

分成两套槽，只把覆盖推迟了一次。等到下一次调用复用开始槽时，旧通知一定已被读走吗？固定同一组参与者和同一块号，假定每次调用都先在 `start` 会合，再在 `end` 会合，各次调用严格串行。

快端能发出下一次 `start`，说明它已经等到了慢端本次的 `end`。慢端能发出这个 `end`，说明它已经读到了快端本次的 `start`。所以旧的开始通知已经用完。同样，快端发下一次 `end` 之前必须见到慢端下一次 `start`，慢端也就已经通过本次的 `end`。两次会合互相保证了对方的槽可以重用。

这条推理只排除了通知被覆盖。中间数据的写入对接收线程可见，仍然要靠前面的发布、获取和块内屏障。如果并行发起两次调用，共用信号区之前必须重新证明上述次序。
