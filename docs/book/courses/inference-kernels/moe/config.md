---
description: 执行固定源码的 SM90 主机选型函数，用两份同总量直方图检验 expected_m、块高、流水级数与实际任务的关系。
keywords: DeepGEMM、expected_m、masked_m、SM90、GEMM 配置、性能模型
updated: 2026-12-27
pageClass: compact-tables
---

<script setup>
import Estimate from './Estimate.vue'
</script>

# 预期专家行数怎样影响 DeepGEMM 的内核选型

掩码接口已经把每位专家的实际行数放在显存里，为什么还要传一个主机整数 `expected_m`？

主机要在提交计算之前选一组块形状、流水级数和线程组织。把设备刚算完的路由直方图取回主机再决定配置，会引入等待。这个接口允许主机先根据典型负载选型，让设备稍后按真实行数遍历。**选型允许估错，遍历必须精确。**

## 从一个整数估计整张网格的工作

[SM90 的掩码入口](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp#L217-L277)将预期行数写入 `GemmDesc`，调用 `get_best_config`。稍后，传给内核的分组元数据指针指向 `masked_m`。对候选块形状 $(B_M,B_N)$，估计任务数和真实任务数分别为

$$
\hat J=E\left\lceil\frac{\hat m}{B_M}\right\rceil
          \left\lceil\frac{N}{B_N}\right\rceil,\qquad
J=\sum_e\left\lceil\frac{m_e}{B_M}\right\rceil
          \left\lceil\frac{N}{B_N}\right\rceil.
$$

即使 $\hat m$ 就是算术平均，先取平均也抹掉了空专家和各个尾部。下面固定 32 位专家，每位预留 256 行，$N=2048,K=4096$，给选型器 132 个 SM 的预算。对照两份都有 2048 次分派的输入。

<Estimate />

均匀批每位 64 行，混合批把 `[193,63,0,0]` 重复八次。看四位专家就够了。块高 64 时，均匀批需要 $1+1+1+1=4$ 个行块，混合批要 $4+1=5$ 个。块高 128 时，均匀批仍要四块，混合批只需 $2+1=3$ 块。**同一份偏斜负载，比较方向随块形状反转了。**

## 启发式模型为什么切换块高

[候选枚举](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L16-L119)给掩码路径考虑 64、128 两种块高，列宽还要满足指令、尺度、共享内存和多播限制。每个候选的输出暂存、操作数和尺度占用决定能容纳几级流水。固定列宽 128、归约块长 128。沿[共享存储计算](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L148-L189)代入两种块高，模型给每块的预算为 232448 字节。

| 共享存储 | 块高 64 | 块高 128 |
|---|---:|---:|
| BF16 输出暂存、屏障与权重尺度 | 16 768 B | 33 152 B |
| 每级激活、权重与激活尺度 | 24 832 B | 33 280 B |
| 可容纳的完整级数 | 8 | 5 |

其中 64 行块每级需要 $64\times128$ 字节激活、$128\times128$ 字节权重和 $64\times4$ 字节激活尺度。把 16768 从总预算扣除，再除以 24832 向下取整就得到 8。块高翻倍，权重块不变，激活和输出变大，于是能同时暂存的阶段变少了。

[代价估计](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp#L201-L258)在候选之间比较 L1、L2 的估计周期。先按块计算两份操作数与结果的字节，在 L2 侧考虑簇内多播能共享的份额。再乘 $\hat J$，按模型带宽换算成周期，取两层中较大的一项。令 $P$ 为给定的 SM 数，模型再除以

$$
u=\frac{\hat J}{P\lceil\hat J/P\rceil}.
$$

这个因子惩罚不完整的末轮。源码对单轮多播还有单独限制。模型有意省略了若干视作候选共同成本的项。它可以用于比较候选，不能把其周期直接当作设备完成时间。

设 $B_N=128$。$\hat m=64$ 时两种块高都估成 512 项，较矮的块能减少无效行。$\hat m$ 升到 96，64 行块的估计数翻倍，128 行块仍是 512 项。此时两种方案预估的行槽总量相同，较高的块能让更多行共用一次权重搬入。完整比较还要计入多播方向和其他列宽，不能仅用行槽数宣布胜负。

## 用上游选型函数和整数调度器检查任务数

随书[主机程序](../../../../../examples/inference-kernels/moe/upstream.py)检查固定提交的六个文件摘要，保留候选枚举、评分、配置比较和调度器的函数体，用 [C++ 适配代码](../../../../../examples/inference-kernels/moe/probe.cpp)提供本例所需的类型大小、整数运算、默认设置和模拟的 `blockIdx.x`。它在 CPU 上调用上游选型函数，也实例化了两种选中配置的整数调度器，逐项检查每个有效矩阵块恰好到达一次。

| $\hat m$ | 选中块 $M\times N$ | 簇 $M\times N$ | 流水级数 | 估计任务 | 均匀 / 混合实际任务 |
|---:|---|---|---:|---:|---:|
| 32 或 64 | 64 × 128 | 2 × 1 | 8 | 512 | 512 / 640 |
| 96 或 128 | 128 × 128 | 1 × 2 | 5 | 512 | 512 / 384 |
| 192 或 256 | 128 × 128 | 1 × 2 | 5 | 1024 | 512 / 384 |

[配置与枚举记录](../../../../../examples/inference-kernels/moe/results/upstream.txt)的前四行是调度器统计，随后是选型结果。最后两档估计值不同却选择了相同布局。已经生成的内核以同样的规则遍历同一份 `masked_m`。而前两档跨过了选型边界，任务数可以间接随预期而变化。

这里没有启动 SM90，也没有测量哪个配置更快。混合批的 384 项每项覆盖 128 个行槽，640 项每项只覆盖 64 个行槽。继续追到[调度器的寻址过程](./scheduler.md)，才能分辨其中哪些部分真的需要矩阵运算。
