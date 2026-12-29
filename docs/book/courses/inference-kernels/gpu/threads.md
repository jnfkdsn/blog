---
description: 写出两个 CUDA 工作划分，证明长度不一的每一行都能被完整覆盖，找出需要协作的线程。
keywords: CUDA C++、线程索引、threadIdx、blockIdx、CTA、步长循环、行归约
updated: 2026-12-26
pageClass: compact-tables
---

<script setup>
import Ownership from './Ownership.vue'
</script>

# 从一行一个线程到一行一个线程块

注意力最终要把许多位置上的贡献合成一个输出。暂时只看一个分量，假定每个位置的贡献已经算好。剩下的工作就是求和。这样的计算叫**归约**，它把一组输入合成为更少的结果。

设矩阵有 $R$ 行，每行预留 256 个 FP32 元素。第 $r$ 行的前 $n[r]$ 个元素有效，$0\le n[r]\le256$。后面的内容不能参与计算。要求每行返回一个数

$$
y[r]=\sum_{j=0}^{n[r]-1} x[r,j].
$$

空行返回 0。实际存储允许相邻两行之间有空隙，从本行起点到下一行起点相隔 `stride` 个元素。这个数和行内有效长度是两件事。

## 给每个输出分配一个 CUDA 线程

从 CPU 循环出发，外层枚举行，内层枚举有效列。不同的行之间没有依赖。把外层循环交给 GPU，写在内核里的代码只需描述**一个线程**的工作。

```cpp
__global__ void serial(const float *x, const int *n,
                       int stride, float *y, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float total = 0;
    for (int j = 0; j < n[r]; ++j)
        total += x[r * stride + j];
    y[r] = total;
}
```

`__global__` 标记这个函数可以作为 GPU 内核启动。主机给出存放在设备上的数组地址和两个整数。下面每块放 128 个线程，第一项给出启动多少块，第二项给出每块放多少线程。

```cpp
serial<<<(rows + 127) / 128, 128>>>(x, n, stride, y, rows);
```

在这个一维网格里，`blockDim.x` 给出每块的线程数。`blockIdx.x` 是块的编号，`threadIdx.x` 是线程在块内的编号，两个编号都从零开始。若有 130 行，块 0 处理 0 到 127 行。块 1 中编号 0、1 的线程处理 128、129 行。其余线程必须在访问 `n[r]` 之前退出。

这样写正确、简单，却没有展开行内的工作。八行各有 256 个数时，只有八个线程做加法，每个线程都要沿着同一个累加器算 256 次。要让更多线程参加，可以把一行拆开。

## 用商和余数确定线程持有的列

改成每行启动一个块。用 $T$ 个线程处理一行，线程 $t$ 取第 $t,t+T,t+2T,\ldots$ 列。代码变成

```cpp
int r = blockIdx.x;
int t = threadIdx.x;
float part = 0;
for (int j = t; j < n[r]; j += blockDim.x)
    part += x[r * stride + j];
// part 现在只是这个线程的部分和
```

列号除以 $T$ 的余数恰好是线程号，商是它在该线程中的迭代号。这个分解唯一，所以每个有效元素都能找到负责它的线程，也不会被重复计入。

<Ownership />

取 $T=32,n[r]=97$。前三轮每个线程各读一次。最后只剩第 96 列，余数为 0，由线程 0 再读一次。改成 $T=128$ 时，97 个线程各读一次，其余 31 个线程的部分和为零。两种方案都读了 97 个数，接下来要合并的部分和却有 32 与 128 个之别。

## 归约的最后一步是谁来写

第一版里每个线程都能独自写出答案。第二版如果直接写 `y[r] = part`，同一块内许多线程会写同一个位置。即使让它们排好顺序，最后一个部分和也只代表一部分列。换成 `+=` 同样不够，两个线程可能先读到同一旧值，分别加完再写回，丢掉其中一次更新。

需要让不同线程的部分和先相遇，最后由一个线程写出结果。GPU 对同一线程束内的交换、同一块内的共享、不同块间的协作提供了不同条件。接下来的两篇先认识这些执行单位。第 4 章将[补齐归约](./shuffle.md)。

## 编译 CUDA 内核并核对八行结果

把[工程](../../../../../examples/labs/index.md#inference-kernels)解压，在 `examples/inference-kernels` 目录按[手册](../../../../../examples/inference-kernels/README.md)准备 GPU 环境。若目标为本例的 sm_89，在 Linux 中运行

```bash
mkdir -p runs
nvcc -std=c++17 -O3 -arch=sm_89 -lineinfo -Xcompiler=-fPIC -shared rows.cu -o runs/rows.so
python3 runner.py
```

[完整 CUDA 程序](../../../../../examples/inference-kernels/rows.cu)有三个入口选项。`runner.py` 用 PyTorch 分配输入、输出，通过共享库传入地址，并在当前流上启动计算。长度依次是 0、1、31、32、33、97、251、256。第 $r$ 行第 $j$ 列填入 $512r+j+1$，无效列填 NaN。第 5 行的结果可独立算为 $97\times2560+97\times98/2=253073$。

[运行结果](../../../../../examples/inference-kernels/results/native.txt)中的三种分工都通过了逐行核对。如果每行都填 1，错把两行的起点交换，程序还可能通过测试。用行号让不同位置可以区分，能更早查出地址错误。没有 GPU 时也可以按刚才的列分配规则分摊这 97 项，检查漏算最后一列会少多少。
