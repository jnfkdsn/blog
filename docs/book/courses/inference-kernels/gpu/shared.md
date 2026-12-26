---
description: 为四个线程束安排共享存储交接，区分写入所有权、可见性、bank 冲突与广播。
keywords: shared memory、bank conflict、__syncthreads、block reduction、Triton
updated: 2026-12-26
pageClass: compact-tables
---

# 跨 warp 归约如何使用共享内存和屏障

把一行改给 128 个线程，局部和就分散在四个 warp。各做一次 shuffle 以后，线程 0、32、64、96 各自握有一份正确的和。线程 0 再执行一次 shuffle 也读不到线程 32。它们虽然属于同一个块，却不在同一组交换者里。

CUDA 的共享内存由同一线程块中的线程共同访问，生命周期覆盖这次块执行。这里为四个 warp 各分配一个 FP32 位置，开销只有 16 字节。

## 四个写者，一个 warp 读取

[四束版程序](../../../../../examples/inference-kernels/rows.cu)接在每个 warp 的第一次归约之后。这里 `Warps=4`，`t` 是块内线程编号，`lane=t%32`，`warp=t/32`。

```cpp
__shared__ float subtotal[Warps];
if (lane == 0) subtotal[warp] = part;
__syncthreads();

if (warp == 0)
    part = warp_sum(lane < Warps ? subtotal[lane] : 0.f);
if (t == 0) y[r] = part;
```

行长 97 时，四份中间量分别对应 0 至 31、32 至 63、64 至 95 和 96 这四段。最后一个 warp 只有一个线程读到输入，但它照常写出自己的小计。行长若降为 96，这个位置应当**写入零**。新分配的共享内存没有替我们清零的保证。

`__syncthreads()` 是块内屏障。先到的线程必须等其他线程到达，屏障前的共享写入对块内后续读取可见。这样即使 warp 0 最先完成自己的部分，也无法在 warp 3 写完之前读走它的位置。若把屏障挪进 `if (warp == 0)`，其余三个 warp 都不经过这个屏障，块内协作便失去了保证。`__syncwarp()` 同样无法替换它。

屏障后，warp 0 的前四个 lane 每人读一份。余下 28 人提供零，全束做第二次归约。最终只有线程 0 写全局输出。这里没有下一轮写入 `subtotal`，因而无需再为这个数组加屏障。若循环复用同一片空间，写者下次覆盖前还需要保证读者已经用完。一个屏障只能解决放置点两侧的顺序问题。

## 共享内存的 bank 冲突与广播

共享内存由可并行工作的存储体（bank）组成。在本课设备上，连续的 32 位字按编号轮流映射到 32 个 bank。以起点落在 bank 0 为例，第 $j$ 个 FP32 数落在 $j\bmod32$。

本例读四个小计时，活跃的四个 lane 访问四个不同的 bank。若把它扩展成二维中间表，情况可能很不一样。设一个 warp 执行一条标量 FP32 读取，每个 lane $i$ 选一个元素。

| 访问方式 | 字下标 | bank | 这组读的特点 |
|---|---|---|---|
| 顺着读一行 | $i$ | $i$ | 分散到 32 个 bank |
| 读行宽为 32 的一列 | $32i$ | 0 | 同一 bank 上的 32 个不同字 |
| 给每行加一列空隙再读列 | $33i$ | $i$ | 重新分散到 32 个 bank |
| 全束读同一项 | 0 | 0 | 同一字可以广播 |

同一个 bank 上的不同字会造成冲突，硬件需要分批提供数据。广播说明“同一个 bank”本身还不足以判定冲突。行距加一的代价是每行多占 4 字节，矩阵大时可能影响能同时驻留的块数。宽向量指令还要先看如何被拆成多次服务。详见 [CUDA 共享内存的访问方式](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)。

## Triton 为同一项归约生成了什么

先打开[一束版 PTX](../../../../../examples/inference-kernels/results/o0_s256_w1_default.ptx)，找 `shfl.sync.bfly`。这里用异或选伙伴，例如距离为 2 时，lane 0 和 2 互取，lane 1 和 3 互取。五轮之后，同一 warp 内各个 lane 都能拿到覆盖全束的和。与手写的单向取值相比，最终谁持有完整结果已经不同。

换到[四束版 PTX](../../../../../examples/inference-kernels/results/o0_s256_w4_default.ptx)。第一轮束内合并之后，可以依次找到带谓词的 `st.shared`、`bar.sync`、`ld.shared`，随后只有距离 2 和 1 的两次交换就足以合并四份小计。接下来又有一次共享写入、屏障和读取。编译器选择通过共享空间分发结果，手写版直接让线程 0 写出。

[资源记录](../../../../../examples/inference-kernels/results/blocked.txt)也随之变化，一束版的共享内存为 0，四束版为 16 字节。两份程序遵守相同的输入和输出定义，却在协作步骤、寄存器用量甚至加法顺序上都有选择余地。增加 warp 带来的好处是每个线程自己要累加的项更少。接下来还要看，为了让这些线程一起工作，一个 SM 同时能接下多少行。
