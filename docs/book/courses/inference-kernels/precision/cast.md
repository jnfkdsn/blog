---
description: 删去两个输出通道触发 vLLM 回退，再从 TileKernels 的生产端推导尺度步幅和对齐。
keywords: INT8、vLLM、Triton、TileKernels、scale factor、TMA、fallback
updated: 2026-12-27
pageClass: compact-tables
---

# 量化矩阵乘法的后端回退与尺度张量布局

把上一节的投影从 6 144 个输出通道裁到 6 142 个。矩阵乘法少算了两列，输入、整数码和保留下来的权重步长都没变。原先能运行的 `cutlass_scaled_mm` 现在触发了一个关于**尺度形状**的断言。

## 同一个 Python 函数里的两套约束

[vLLM 的分派入口](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/_custom_ops.py#L816-L832)把输入展平为二维，检查右矩阵的两个维度。在本次 CUDA 环境中，$K,N$ 都是 16 的倍数时走 CUTLASS。缩短 $N$ 后，它把同样的实参传给 [Triton 后备实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py#L150-L165)。

我们给每个输出通道一个尺度。要在 PyTorch 表达 $[M,N]$ 的输出逐列乘尺度，很自然会写成 `[1,N]`。对齐时的实现接受这种写法。后备实现只会把零维或一维张量重排成单列，再检查第二维等于 1。已经是二维的 `[1,N]` 原样保留，恰好过不了检查。

[复现程序](../../../../../examples/inference-kernels/precision/linear.py)把这组连续尺度展平为 `[N]`，数据顺序保持不变。这次 [设备记录](../../../../../examples/inference-kernels/precision/results/linear.json)的 `narrow` 项显示 `scaled_mm_kernel`，相对同码参照的误差是 0.0208%。回退改变了执行后端，保留了整数输入。若调用方决定改用 FP16，还要说明从原权重重算，还是从整数码还原。后者保留了量化偏差。

## 尺度矩阵的逻辑坐标和物理地址

每个输出通道一个尺度时，改成一维就能化解这次不兼容。若一行有多组，展平可能悄悄打乱对应关系。看另一个生产端 [TileKernels 的逐 token 转换](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_token_cast_kernel.py#L24-L94)。这里生成的是 E4M3 或 E2M1 浮点码，隐藏宽度要求是 64 的倍数，每 16 或 32 个通道共享尺度。下面只推导源码中的地址。

取 33 行、宽 128、每 32 个值一组，逻辑尺度矩阵有 $33\times4$ 项。令 $i$ 为行号，$g$ 为组号，都从 0 起。

| FP32 尺度的存法 | 物理元素数 | $(i,g)$ 的元素偏移 | $(32,2)$ |
|---|---:|---|---:|
| 紧凑行主序 | 132 | $4i+g$ | 130 |
| CUDA 列主序，按 16 字节对齐 | 144 | $36g+i$ | 104 |

第二种先把 33 向上取整到四的倍数 36，让下一列起点仍然对齐。分配 $4\times36$ 项，切掉每列末尾三个空位，再返回转置视图。视图的形状还是 $[33,4]$，步幅变成 $(1,36)$。[分配和返回代码](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/common.py#L193-L253)保留了物理行距。此时若强制做一次连续化，可能得到数值完全对的尺度，却又失去下游搬运要求的布局。

## 先看目标设备，再决定由谁产生尺度

[坐标函数](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/common.py#L326-L336)还要处理 UE8M0 的打包。[每包尺度数量](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/common.py#L75-L80)在 CUDA 为四个，在这版 Ascend 分支为两个。以下按 CUDA 推导。在启用对齐列主序的常规打包分支，字节坐标变成 $(\lfloor g/4\rfloor,4i+g\bmod4)$。外部已经提供尺度时，入口对只做转换的模式限制更严，只接受行主序、未打包的尺度。与其先产出一种布局，再专门启动内核搬一遍，不如从消费端的地址式反推生产端应该写在哪里。

这份源码中，CUDA 在不超过 4 096 个 token 时选择小批分支。Ascend 路径还要求启用随机舍入才设置同一标志，列主序的分配也没有沿用 CUDA 的补齐条件。这些是固定版本的选择，不能据此判断两台设备的速度。接下来把注意力移到尺度所代表的数值上，看看[浮点码的间距和动态范围](./float.md)会怎样改变误差。
