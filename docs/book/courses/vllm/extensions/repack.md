---
description: 推导融合层的三个参数形状，跟踪打包轴变化、零点重排和设备上的最终尺寸。
keywords: vLLM、Marlin、AutoAWQ、权重重排、QKV 融合
updated: 2026-12-30
pageClass: compact-tables
---

# 从 AWQ 文件布局到 Marlin 内核布局

第 33 章验证权重时，把设备参数按行拆开就能与文件逐项比较。现在打开同一个 QKV 投影，设备上的 `qweight` 只有 64 行，竟有 8192 列。直接切前 2048 行已经失去意义。

理解这种转换要先固定数学坐标。这个投影始终是 1024 个输入、4096 个输出。文件和内核在改变的是**哪些四位数放进同一个字，哪些字放在一起**。

## 装载器沿哪个方向拼接

[分组文件](../../../../../examples/vllm/extensions/lowbit.py)中的 Q 投影有 $K=1024,N=2048$。沿输出方向八项一字，所以 `qweight` 是 `[1024,256]`。一列权重有八组，`qzeros` 为 `[8,256]`，`scales` 不打包，为 `[8,2048]`。K、V 的输出宽度各减半。

将三份投影融合时，`qweight` 和 `qzeros` 沿第二维依次写入 256、128、128 个字。`scales` 的三个区间却是 2048、1024、1024 个浮点数。[创建参数时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L474)要把打包轴与打包倍数告诉装载器，否则同一个投影偏移不能同时用于三张表。

| 参数 | 刚填完融合层 | Marlin 准备完成 |
|---|---|---|
| `qweight` | 1024 × 512 | 64 × 8192 |
| `qzeros` | 8 × 512 | 8 × 512 |
| `scales` | 8 × 4096 | 8 × 4096 |

表中两列分别取自[装载器返回时和引擎就绪时](../../../../../examples/vllm/results/extensions/marlin.json)。后两项形状相同，内容的次序仍然会变。

## 中间有一次打包轴交换

[通用转换](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L125)先把一个字展开成八项，恢复自然通道次序。此时可以按 $[1024,4096]$ 的逻辑矩阵理解。接下来把连续八个**输入**位置的同一输出通道合进一个字，获得 `[128,4096]`。举例来说，原先 $W_{0,1}$ 与 $W_{0,2}$ 同字。现在与 $W_{0,1}$ 同字的是 $W_{1,1}$ 到 $W_{7,1}$。

零点也要先纠正槽序，再转置，将输出通道沿第 0 维重新打包。临时形状为 `[512,8]`。这是面向后端的中间表示，还不能直接当成最终的内核输入。

[Marlin 实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L80)随后调用[专用重排内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/quantization/marlin/gptq_marlin_repack.cu#L231)。这里每 16 个输入位置组成一片，输出形状是 $[K/16,16N/8]$。尺度也要[按内部计算的分组方式排列](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L509)。同一个位置上读到的四位码、零点和尺度必须仍属于同一逻辑通道。

## 重排可以保持容量，却需要临时空间

从 1024 × 512 到 128 × 4096，再到 64 × 8192，三者都是 524288 个 int32，恰好 2 MiB。这个等式只检查了容量。把两个通道的尺度交换，等式依然成立。

转换还可能同时持有原张量、解开的临时张量和目的缓冲。仅仅将这张矩阵的每个四位码暂时展开成一个 int32，就有 16 MiB。它不会永久保留，也不能简单乘以层数估算峰值。下一步要先确认实际选中了哪条实现，再按那条路径检查数值和内存。
