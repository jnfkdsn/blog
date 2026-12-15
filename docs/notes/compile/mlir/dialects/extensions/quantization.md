---
order: 10
title: 量化类型与整数计算的边界
updated: 2026-11-24
---

# 量化类型与整数计算的边界

用 8 位整数存储浮点张量可以减少数据量，同时需要保存整数与实数的对应关系。例如，存储值 128 若表示实数 0，后续乘法、累加和输出缩放都要遵守这个约定。

MLIR 的 Quant 类型保存这种数值映射。本章先追踪一个数怎样量化、怎样恢复，再说明如何用这些信息构造整数计算并选择目标实现。

## 1. 存储值与表达值

本例采用均匀量化，scale=0.25，zero point=128，存储范围0到255：

```text
real ≈ (q - 128) × 0.25
q = clamp(round(real / 0.25) + 128, 0, 255)
```

选择明确的最近偶数舍入约定后，几个例子为：

| real | q | 恢复值 |
|---:|---:|---:|
| -0.5 | 126 | -0.5 |
| 0 | 128 | 0 |
| 0.75 | 131 | 0.75 |
| 0.3 | 129 | 0.25 |
| 40 | 255 | 31.75 |

这两种误差来源不同：0.3 落在量化网格之间，需要舍入；40 超过表示范围，需要饱和。[Quant 设计](https://mlir.llvm.org/docs/Quantization/)给出了存储值、表达值、scale 和 zero point 的对应关系。

## 2. 类型保存映射，操作表达边界

对应的 MLIR 类型为：

```text
!quant.uniform<u8:f32, 0.25:128>
```

u8描述存储范围，f32是表达类型，后面保存scale与zero point。一个小片段是：

```text
%q = quant.qcast %x
    : tensor<4xf32> to tensor<4x!quant.uniform<u8:f32, 0.25:128>>
%y = quant.dcast %q
    : tensor<4x!quant.uniform<u8:f32, 0.25:128>> to tensor<4xf32>
```

qcast 引入量化，dcast 回到表达类型。量化造成的误差会保留下来，例如表中的 0.3 经这两步后变为 0.25；优化时也需要保留这种数值行为。

scast则连接量化类型与原始整数存储。例如从该量化张量得到`tensor<4xi8>`，仍保留同样的整数位模式；它不执行上面的反量化公式。固定实验把目标改为i16会被拒绝，因为存储类型不匹配。

## 3. 整数 Matmul 还缺什么

若A、B分别使用scale sA/sB和zero point zA/zB，实数乘积和可表示为：

```text
acc = Σ (qA[k] - zA) × (qB[k] - zB)
real_result ≈ sA × sB × acc
```

输出到另一个量化网格时，需要按输出 scale 重新缩放、舍入、加输出 zero point 并裁剪。累加器通常使用更宽的类型，以容纳多项乘积的和。

从 Quant 类型进入整数硬件路径，需要构造支持这些规则的操作，再 lower 到目标指令或库。参数可以保存在类型或属性中，后续消费者通过它们取得计算所需的约定。

per-axis 量化为所选轴上的不同位置保存参数，例如各输出通道有独立 scale。reshape、transpose 和布局变换需要同步维护参数轴与数据的对应。

## 4. 校准、混合精度与验证

scale和zero point从哪里来，是另一个问题：可能来自模型显式参数、校准统计或训练过程。Quant类型保存选定结果，不自动证明校准分布适合未来输入。

缺少整数实现的部分可以保留浮点计算，在边界插入转换。选择方案时，需要一起衡量精度损失、转换开销和目标执行效率。

本章IR经过固定版本解析和往返，数值表由独立公式模型核对。没有执行量化模型或测量整数kernel；下一阶段若选择真实量化项目，应补算子约定、输出误差、校准数据与目标指令证据。

## 依据与实践

固定定义：[QuantTypes](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Quant/IR/QuantTypes.h)、[QuantOps](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Quant/IR/QuantOps.td)。[25 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/25-domain-extensions)包含qcast/dcast/scast及存储类型反例。有限练习：改变zero point后重新计算实数0的整数表示，解释padding应该填什么。
