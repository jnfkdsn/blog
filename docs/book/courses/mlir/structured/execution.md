---
title: 从张量返回值到 CPU 逐项核对
description: 沿同一份结构化输入核对两种调用、输入保护、错误形状和输出独立性，区分三个层次的证据。
keywords: 实际执行、CPU、参考实现、差分测试、One-Shot Bufferize、只读、bufferization.writable、输出缓冲区、调用边界
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import Delivery from './Delivery.vue'
</script>

# 从张量返回值到 CPU 逐项核对

用同一份输入，分别调用只返回 Z 的函数和同时返回 C、Z 的函数。即使两份 Z 完全相同，还不能宣布成功。它们可能共用一个错误的实现。更隐蔽的是，两次都算出了正确数字，却在返回前改动了调用者准备留给下次使用的初值。

## 先独立算出要观察的值

打开[宿主对照](../../../../../examples/mlir/tensor-compiler/structured/native.py)，找到 `example(2)`。它与第 36 章可以点选的矩阵相同，另有一个按列使用的偏置向量。

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
B=\begin{bmatrix}2&0&-1\\1&3&2\end{bmatrix},\quad
D=\begin{bmatrix}5&6&7\\8&9&10\end{bmatrix},\quad
b=[10,-2,4].
$$

`reference` 直接按坐标求和，再按列加偏置。它不读 Linalg 的映射，也不调用编译后的矩阵乘法。先保留 C，再新建 Z，得到

$$
C=\begin{bmatrix}9&12&10\\18&21&15\end{bmatrix},\qquad
Z=\begin{bmatrix}19&10&14\\28&19&19\end{bmatrix}.
$$

两个矩阵形状相同，给了我们一次检验测试方法的机会。在[分解后的程序](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)里，只把 `@both` 末尾的 `return %4, %5` 改成 `return %5, %4`。类型检查仍然通过。实际调用时，第一份输出左上角从 9 变成 19，第二份从 19 变成 9。`@last` 没有改动，单测这个入口会放过错误。

把偏置全改成 0，两份矩阵逐项相等。再试一次交换，连核对 `@both` 的全部元素都看不出差别。能否查出这处错误，既取决于调用哪个入口，也取决于输入能否让两个结果不同。

随书脚本保留正确的返回顺序。除了上面的数据，它还用固定种子更换元素，改变 $M,K,N$，分别核对每个位置。

## 结构化程序和测试调用者的分界

从[源操作](../../../../../examples/mlir/tensor-compiler/structured/inputs/contract.mlir)运行 `--split-bias`，产生的[两份张量函数](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)还只描述值。为在 CPU 上观察这些值，[`check.py`](../../../../../examples/mlir/tensor-compiler/structured/check.py)另接了[两个小函数](../../../../../examples/mlir/tensor-compiler/structured/inputs/caller.mlir)。

| 入口 | 传入的输入 | 预先准备的输出空间 | 内部调用 |
|---|---|---|---|
| `read_last` | A、B、D、b | 一块放 Z | `@last` |
| `read_both` | A、B、D、b | 一块放 C，一块放 Z | `@both` |

如果还不熟悉 `memref`，目前可先把它理解成携带地址、尺寸和步长的存储描述。测试调用者只用紧凑、互不重叠的存储。`bufferization.to_tensor` 让张量程序取得输入值，`bufferization.materialize_in_destination` 指定结果最终要放进哪块可写空间。`restrict` 在这里依赖宿主确实分开分配这些数组，不能把同一块空间同时当成几份独立输入输出。

构建脚本接着把张量计算改成存储上的操作，生成循环、LLVM IR 与本机代码，装入 `runs/main.so`。这一系列步骤只为本节提供可执行的观察手段。之后要研究别的分块和存储选择，保留的起点是 `structured.mlir`，无需从 `main.so` 反推矩阵乘法。

## 顺着一次读取查初值有没有被改动

对第 1 行第 0 列，初值为 8。乘加结束得到 $8+3\times2+4\times1=18$，再加偏置得到 28。只交出 28 时，原来存放 18 的位置可以给谁用？若调用者还要取走 18 呢？

<Delivery />

图里画的是本次工具链在这份输入上生成的安排。运行 `python3 check.py --build --compare`，在 `runs/main-loops.mlir` 中找到形状检查之后的第一次 `memref.copy`。也可以先读按函数摘出的[复制、写入与返回](../../../../../examples/mlir/tensor-compiler/structured/results/delivery.txt)。两份函数都先把第 3 个矩阵参数 `%arg2` 的内容复制到新分配的 `%alloc` 中，分歧出现在加偏置时。

| 查哪一步 | `@last` | `@both` |
|---|---|---|
| 乘加写到哪里 | `%alloc` | `%alloc` |
| 加偏置从何处读，又写回哪里 | 都在 `%alloc` | 复制到 `%alloc_9`，在副本上读写 |
| 内部函数返回什么 | `%alloc` | `%alloc` 和 `%alloc_9` |

在 `@read_last` 和 `@read_both` 的调用点，还能分别找到一次与两次向宿主输出空间的复制。内部为保留 C 多做的一次复制，即使去掉测试调用者也能在 `@both` 里找到。至于[是否一定得先复制 C](../buffers/copies.md)，需要进一步分析加偏置时从哪里读初值，又把结果写到哪里。

原程序在 D 上显式写了 `bufferization.writable = false`。若在个人副本里只去掉这个属性，重新生成后，当前工具可以在 `@both` 内直接向 `%arg2` 写入。继续追到 `read_both` 的调用点，却能看到它先为初值制作了副本。此时内部的第 3 个参数已经指向副本。

因而在内部看到一次写入，还得追问这次调用传进来的究竟是哪块存储。同样的外部结果可以对应不同的内部安排。这里特意保留显式只读声明，让这份基线先做形状检查，再复制初值。

## 有效输入、失败路径和返回之后

[结果记录](../../../../../examples/mlir/tensor-compiler/structured/results/calls.txt)覆盖 80 组形状和三个手算输入。每组都对照 `@both` 与 `@last`，另用 `@orders` 单独比较偏置位置。代码还检查调用前后四份输入、数组两侧的保护值，并在非空时改写第二份输出的一格，重读第一份输出。

这个改写检查的是**宿主交付的两份结果**。外层已经为它们提供独立空间，所以这一项通过，不能反推任何中间张量都用了独立存储。保护值未变也不能排除越界读。空输出更需留意。测试调用者按 D 的形状预留空间，内部的结果形状没有作为单独的返回值传出。此时一次成功调用可以检查控制流能否通过，却无法靠逐元素比较区分两种空形状。[零宽重塑](./reshape.md#零宽张量的行数由谁决定)正好提供了一个对照，想看出 4 行和 7 行的区别，可以专门返回行数。

[八次失败调用](../../../../../examples/mlir/tensor-compiler/structured/results/rejections.txt)分别让两条路径遇到行数、收缩长度、初值列数或偏置长度不符。失败在子进程中观察。脚本同时核对了本版两份函数里的四条断言位于复制、取数和写入之前。只看到进程终止，原本也无法知道失败前做过什么。

这套调用者预先知道结果大小，主动分配紧凑的输出。换成具有偏移、额外行间距的视图，或让被调函数返回自己分配的空间，都需要重审约定。下一专题从 MemRef 开始，最后在[宿主调用](../buffers/host.md)中重新检查这些条件。
