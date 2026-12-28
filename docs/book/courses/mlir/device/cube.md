---
title: 显式片上存储下的矩阵乘数据路径
description: 从一块矩阵的输入集合走到 AscendNPU-IR 的搬入、矩阵计算与写回，辨认每层的最后一个读者。
keywords: NPU、AscendNPU-IR、Cube、存储层次、MTE、L0C、FIX
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 显式片上存储下的矩阵乘数据路径

前四章中，线程既计算地址，也亲自写槽。换一台机器，数据可能由专用搬运单元送到计算单元，几个单元还能各自向前执行。此时最先要重画的是一块数据的路径。仍然可以追问谁生产、谁消费和什么时候允许覆盖。

这里回到[从输出切片反推乘积](../scheduling/contraction.md)的思路，只研究 $C=AB$，没有偏置。用 FP16 输入、FP32 累加与输出。我们选取 AscendNPU-IR 固定提交中 [`ASCEND_V220` 的矩阵模板](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/mma_block.h#L39-L75)。它给出了可以逐项检查的存储与事件安排。下文的尺寸用于代入其中的局部公式，没有将上一章的交换程序编译到 NPU，也没有在设备上跑这组尺寸。

## 从输出块向前找数据

取 M 行 N 列输出。假设 K 维分成连续的几段 $J_0,J_1,\ldots$，一段 K 长度为 k 的计算需要 $M\times k$ 的左操作数和 $k\times N$ 的右操作数。沿着 K 前进，输出位置不变，部分和的寿命跨过了每一次操作数替换。

在这个模板中，GM 是保存完整输入输出的全局存储。L1 暂存搬入的块。矩阵单元从专门的 L0A、L0B 取操作数，并在 L0C 更新累加结果。沿[外层计算](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/core/gemm_core.h#L136-L157)的 `Mma` 和 `EpilogueStore` 往下找，可以把几条路径并排写出来。

```text
GM 中的 A  ──MTE2──▶ L1 的 A 区 ──MTE1──▶ L0A ─┐
                                              ├─ M ─▶ L0C ──FIX──▶ GM 的 C
GM 中的 B  ──MTE2──▶ L1 的 B 区 ──MTE1──▶ L0B ─┘       ↺ 累加
```

图中的 MTE2、MTE1、M、FIX 是这里区分的搬入、局部装载、矩阵运算与结果输出流水。图表示生产和消费，不能按箭头个数估计周期。两侧的搬运还涉及布局。例如[块模板](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/mma_block.h#L50-L63)为 A、B 选用带有布局参数的迭代器。搬运量相同的两个实现，可能只有一个能让下一条矩阵操作按预期取数。

## 每层有自己的释放点

假定一块 A 从 L1 分三次送到 L0A。第一次局部装载结束时，第一片已经可以计算，但 L1 里还有两片要读。等第三片装入 L0A，这次对 L1 的读取才结束。此时即使第三次乘加没有完成，只要其他使用者也已离开，就可以为下一块重新使用 L1 的这段空间。

反过来，矩阵计算用完第一片 L0A，并不允许写回最终 C。L0C 里的部分和仍然要参加后两次计算。称它们都为“片上缓冲区”没有错，却不足以推导任何一对覆盖操作的先后。

下一步先计算一块数据究竟要分几次局部装载，再对照模板找到各自的完成通知。
