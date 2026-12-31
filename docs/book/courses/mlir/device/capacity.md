---
title: 矩阵块的容量约束与 K 维分段
description: 从 V220 模板的对齐单位和每半区容量推导 K 上界，分清有效长度、物理跨度和存储预算。
keywords: NPU、矩阵分块、K 维切分、L0A、L0B、L1、对齐、容量模型
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import Capacity from './Capacity.vue'
</script>

# 矩阵块的容量约束与 K 维分段

一块 $128\times256$ 的输出，归约长度 145。把整个输入块放进 L1 以后，矩阵单元可以一次装下这段 K 的全部操作数吗？

[这份模板的硬件参数](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/common.h#L25-L42)给 L1 留 512 KiB，L0A 与 L0B 各 64 KiB，L0C 为 128 KiB。以下 KiB 均按 1024 字节。把这四个数字加起来再与总需求比较没有意义，右操作数不足的空间不能从累加器那边匀过来。

## 有效尺寸、对齐尺寸与存储预算 {#先确定每一层计价的尺寸}

[形状参数](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/params.h#L55-L83)里，一个 32 字节子块容纳 16 个 FP16，一个 512 字节分形含 16 个子块。在当前相同的输入类型下，所用的两个取整单位都等于 16。记 $\widehat x=16\lceil x/16\rceil$。给这块计算选取恰好容纳取整结果的名义块尺寸 $(128,256,160)$，下文三元组一律按 M、N、K 排列。

- A 的一份占 $128\times160\times2=40$ KiB，B 的一份占 $160\times256\times2=80$ KiB。
- [L1 的两个交替区域](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/block/mma_block.h#L69-L106)各容纳一对 A、B，一共 240 KiB。这里两块的元素数本身已是 256 的倍数，按 512 字节再取整不增加空间。
- 为完整的 FP32 累加块在 L0C 预算 $128\times256\times4=128$ KiB，恰好用尽这一项。

这是针对指定布局的局部预算。遇到更大的名义块，不能用最后一个小尾块的有效形状缩减已规划的槽距。原程序还可能为其他对象留空间。

## 由两个半区推导一次可装载的 K

[局部模板](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/tile/mma_tile.h#L61-L110)把 L0A 和 L0B 各对半使用，每个半区能容纳 $32768/2=16384$ 个输入元素。一次若装入 k 列 A 和 k 行 B，需要同时满足

$$
\widehat M k\le 16384,\qquad k\widehat N\le 16384 .
$$

满段按 16 的倍数选择。从两个不等式分别解出最大的整数倍，再取较小者。

$$
k_{\max}=16\min\left(
\left\lfloor\frac{16384}{16\widehat M}\right\rfloor,
\left\lfloor\frac{16384}{16\widehat N}\right\rfloor
\right).
$$

A 允许 128，B 只允许 64。长度 145 因此分成 64、64、17。最后一段按 32 留出跨度，不能据此给原来的归约再添 15 个有效乘积。源码里 `kPartRoundA`、`kPartRoundB` 参与装载，`kPartActual` 传给 `MmaPart`。在[无偏置的矩阵调用](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/operators/mma.h#L44-L59)处，`mad` 接受的顺序是 m、k、n，居中的参数仍是有效 K。若算出上界是 0，连一个满粒度段都放不下，应换块，不能拿 0 当循环步长。

<Capacity />

## 矩阵多一列怎样改变分块的空间需求 {#一个维度多一项-哪层先变}

固定 M 为 128，N 从 128 增到 129。取整后的右操作数宽度变成 144。若再用 128 的 K 段，B 需要 18432 个元素，超过半区。最大的整段改为 112。这里只多交付一列，却改变了每次局部装载的范围。

再从原问题分别改两个条件。M 增到 129，取整到 144，L0C 预算变为 144 KiB。此时切短 K 不能缩小这块累加结果。若保持输出块，只把 K 增到 337，同时仍用一个名义块容纳整段 K，L1 两个区域合计 528 KiB。局部 K 分段依然可以是 64，却救不了已经超额的 L1 计划。应当先考虑让 L1 分批装入 K，再为每批做内层切分。

读者可以把 `128 256 145` 交给[直接调用上游形状构造器的小程序](../../../../../examples/mlir/tensor-compiler/device/params.cpp)。它用两个字节的类型代入输入元素，输出 `128 160 160 256`，前两个数是 A 取整后的行列数，后两个是 B 的行列数。这里在 CPU 上只执行形状计算。

[容量模型](../../../../../examples/mlir/tensor-compiler/device/models.py)既按公式计算，也枚举可行的 K 长度复核半区上界。[五组结果](../../../../../examples/mlir/tensor-compiler/device/results/models.txt)排除超过所列预算的选择。未被排除只表示过了这些条件，不能替代指令形状、传输起点、布局、事件和数值语义的检查。
