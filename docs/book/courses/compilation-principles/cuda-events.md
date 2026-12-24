---
title: CUDA 跨流同步与读写次序
description: 在三条流之间安排两次读取和一次覆盖。只调换原分数回传与覆盖的顺序，得到两次稳定、无竞争却交付不同结果的执行。
keywords: CUDA、流、stream、cudaEventRecord、cudaStreamWaitEvent、cudaEventSynchronize、异步复制、完成事件、设备存储
---

# CUDA 跨流同步与读写次序

<span id="用-cuda-事件等待最后一个读者"></span>

以下是同一段程序在一块 RTX 4060 Laptop GPU 上的[两次结果](../../../../examples/compilation-principles/storage/results/events.txt)。

```text
D before R  y=[0 -4 -2]  t=[3 -1 1]
D after R   y=[0 -4 -2]  t=[9 9 9]
```

两次运行都给每一对冲突读写规定了明确的先后。第二次要求复制在覆盖完成后才开始。它遵守了程序员给出的所有等待指令，稳定地交出了错误版本。**执行没有数据竞争，仍然可能没有实现模型的返回约定。**

## 用事件记录和跨流等待建立依赖

把一条 CUDA 流看成一列按序执行的工作。主机把内核调用、复制等操作提交到流里，可以在工作结束前继续提交。实验创建三条显式的非阻塞流，跨流需要的先后关系用事件表达。

先读[程序](../../../../examples/compilation-principles/storage/events.cu)中的四行，省去检查返回码的外层调用。

```cpp
score<<<1,n,0,producer>>>(x, b, t);
cudaEventRecord(ready, producer);

cudaStreamWaitEvent(compute, ready, 0);
center<<<1,n,0,compute>>>(t, y);
```

`score` 是[上一节](./task-order.md)的 P。`<<<1,n,0,producer>>>` 在 `producer` 流上启动一个含 $n$ 个线程的块，这里 $n=3$。每个线程写一格分数。`ready` 记录在它后面。事件完成时，在这个记录点之前提交到该流的输入复制和 P 都已经完成。

第三行把等待放到 `compute` 流里。主机可以继续执行第四行，实际计算差值的 C 却必须等 `ready` 完成。这样就实现了 $P\to C$。`producer` 以后再接到的新任务，不会自动成为这次等待的一部分。

位置很重要。把记录点放在 P 之前，等到的只是更早的工作。对刚创建、还没有记录过的事件先安排等待，也不会自动订阅将来的第一次记录。可以分别查阅 [`cudaEventRecord` 的记录范围](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__EVENT.html)和 [`cudaStreamWaitEvent` 对后续工作的作用](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__STREAM.html)。

## 两个读者如何分别通知覆盖任务 {#为什么记录了两个不同的完成点}

第一份程序中三条流的次序如下。每一行从左到右，括号里是记录的事件名。等待某事件的操作都放在相应的记录调用发出之后。

```text
producer   输入复制 → P (ready)
                    → 等 used、copied → R (replaced)
compute    等 ready → C (used) → Y (returned)
copy       等 ready → D (copied)
```

特别看第二行。C 从 `t` 读完全部分数，写好 `y`，就记录 `used`。接着 Y 从 `y` 向主机复制差值，结束后才有 `returned`。

如果只关心 `t` 能否被覆盖，等到 `used` 就已经排除了 C 这个读者，不必再为 Y 多等一次。但主机若要读差值，`used` 又太早，必须等 `returned`。这两个事件即使放在同一条流里，所代表的完成条件也不同。

还有另一个读者。D 从 `t` 回传分数，在 `copy` 流上完成后记录 `copied`。因此执行 R 的流要合并两份完成信息。

```cpp
cudaStreamWaitEvent(producer, used, 0);
cudaStreamWaitEvent(producer, copied, 0);
replace<<<1,n,0,producer>>>(t);
```

R 的启动位置现在同时晚于 C 和 D。即使 Y 还在传差值，R 也可以开始。

## 没有数据竞争，为什么仍会复制错误的版本 {#让分数复制等待覆盖完成}

第二份程序保留 $C\to R$，去掉 R 对 `copied` 的等待。先提交 R 并记录 `replaced`，再让 D 等 `replaced`。因此完整次序必然包含

$$
P\to C\to R\to D.
$$

R 已经把三个位置都换成了 9，D 只能拿到三个 9。C 在这之前已经写好差值，回传它的 Y 仍会给出正确结果。若只把等待删掉，D 与 R 可能交错，就不能再作出“必然得到三个 9”的推断。

## 主机读取结果和释放存储分别要等什么 {#主机上的两次等待}

程序用 `cudaMallocHost` 分配页锁定的主机内存。`ht` 和 `hy` 分别接收两次 `cudaMemcpyAsync` 的数据。主机要把两个数组的内容打印出来，先执行

```cpp
cudaEventSynchronize(returned);
cudaEventSynchronize(copied);
```

和把等待加入另一条流不同，执行这两行的主机线程要等相应事件完成，成功返回后才使用复制结果。正确版本中，两个结果就绪时 R 仍可能没有结束。程序释放设备存储前还会单独等 `replaced`。

这份实验只检查依赖与内容，没有计时。三条流允许一部分工作同时进行，并不说明机器实际上把它们重叠了多久。下一节先给出一个能手算的[多批次执行模型](./pipeline-space.md)，求出理想重叠还需要多少存储。
