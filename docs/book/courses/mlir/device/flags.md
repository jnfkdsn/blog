---
title: 矩阵流水的就绪事件与缓冲区归还
description: 沿两个方向的 set_flag 和 wait_flag 核对首轮、稳态与末次读取，追踪累加器如何跨段保存。
keywords: set_flag、wait_flag、MTE1、MTE2、PIPE_M、FIX、事件同步、乒乓缓冲
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import Flags from './Flags.vue'
import Lifetimes from './Lifetimes.vue'
</script>

# 矩阵流水的就绪事件与缓冲区归还

现在可以把三段 K 代回实现了。前两段分别使用 L0A、L0B 的第一对和第二对半区，第三段回到第一对。运算单元已经收到“第一段可以算”的通知，是否足够让搬运单元在这对半区写第三段？

## 两个方向，各自传递一种权限

从 [`mma_tile.h`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/tile/mma_tile.h#L102-L174) 提取一对半区的操作，按执行单元重排。MTE1 负责从 L1 填入这对半区，M 负责用它做矩阵乘加。

| MTE1 | M |
|---|---|
| 等 M 归还此半区 | |
| 搬入 A、B | |
| 发出 MTE1 → M 的就绪通知 | 等待这次就绪 |
| | 使用 A、B 更新 L0C |
| | 满足流水次序后，发出 M → MTE1 的归还通知 |

`set_flag(PIPE_MTE1, PIPE_M, e)` 与同方向的 `wait_flag` 配对。反方向的 `set_flag(PIPE_M, PIPE_MTE1, e)` 即便也写着 e，代表的却是另一项事实。源码为两对半区交替使用 `EVENT_ID0` 和 `EVENT_ID1`。要认出一次具体交接，得同时跟踪方向、编号与这是第几次使用。

<Flags />

## 双缓冲的首轮等待如何解除 {#第一轮为什么不会一直等}

若每次装载前都等计算侧归还，第一轮还没有发生过计算，该等谁？[外层初始化](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/core/gemm_core.h#L93-L100)在进入循环之前就为两个半区发出 M → MTE1 的空闲通知。因此首轮和稳态使用同样的等待。末尾的[配对等待](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/core/gemm_core.h#L158-L165)收回这些通知。

对每个半区做归纳。起初有一次空闲许可。MTE1 取得许可后才装载，把就绪通知给 M。M 取得就绪通知、用完这次输入，再归还一次空闲许可。只要两侧对相同方向和编号的轮次理解一致，就不会在本轮读取之前覆盖。这是对所选通信协议的推理，尚未证明整个核函数在所有目标配置下都能前进。

## L1 和 L0C 用的是另两组边

回到更外层。对 A，[搬入 L1](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/tile/load_a_tile.h#L45-L62)前 MTE2 等待 MTE1 归还，填好后发出 MTE2 → MTE1。局部装载器在第一段等待这块输入就绪，在最后一段从 A 区取数后归还它。B 区有自己的事件，用 `eventId + 2`。两个区域不必等矩阵单元计算完整块才归还。

再看累加器。无偏置路径上的 `initC` 要求 `tileId == 0` 且 `kPartIdx == 0`。外层下一块 K 即使重新从内部第 0 段开始，也要保留旧的部分和。如果只检查局部段号，哪怕每个事件顺序都正确，结果也会丢掉先前的贡献。

[最后一次矩阵计算之后](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/mma_block.h#L125-L133)，M 向 FIX 发出通知。[写回路径](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/epilogue_block_store.h#L72-L94)等待它，把结果从 L0C 送往 GM，再通知 M 可以复用。第 56 章的两类依赖仍然适用。这里要为每一层各找一次最后读者，单独一条全组屏障无法替我们指定这些交接对象。

## 三段 K 计算期间，哪些存储还不能覆盖

把 A、B 的最后一次装载分开来看。下图选取依赖允许的一种顺序，把同一对半区都装好的时刻记为该段就绪。为了看清两侧的交接，第 2 段单独画出 A、B 两次装载。图中每列把相关的等待、操作和通知合在一起，描绘交接完成后的占用情况。

<Lifetimes />

从第 5 列读到第 6 列，MTE1 先后读完了 L1 中的两份输入。假如这时来了下一块数据，能覆盖的是 L1 中刚读完的区域。若连半区 0 也一起覆盖，M 还没读到最后 17 项。再看第 8 列，输入半区都空了，L0C 却要等到下一列才能重用。

这张图依赖两个选择。第一，整个 K 在外层只搬入一批。第二，输出块足够宽，一批在内层要拆成三段。接下来看一条[真实的矩阵操作](./contracts.md)，沿库调用找出谁做了分块决定。
