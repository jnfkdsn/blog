---
order: 9
title: HFusion IR
updated: 2026-12-15
tags: [ai-compiler, npu, mlir, hfusion, fusion]
prev: false
next: false
---

# HFusion IR

[AscendNPU-IR 源码与优化案例](./index.md)

HFusion IR 将 arith、math、linalg 等来源的表达整理为便于融合、tiling、bufferization 和 NPU lowering 的结构化操作，向后端暴露：

```text
op 类别
输入 / 输出
输出目标或 init tensor
shape / dtype
具体计算函数
reduce axis 或特殊属性
```

## 基本形状

以两个张量逐元素取最大值为例。

```text
%empty = tensor.empty() : tensor<512xf16>

%0 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<maxf>}
       ins(%arg0, %arg1 : tensor<512xf16>, tensor<512xf16>)
       outs(%empty : tensor<512xf16>)
       -> tensor<512xf16>
```

对每个下标 `i`，`maxf` 只比较 `ins` 中的 `%arg0[i]` 和 `%arg1[i]`。`outs` 将结果与目的张量 `%empty` 配对。这里每个位置都会得到新值，无需读取 `%empty` 的旧内容。后续使用者读取的是 `%0`，箭头后给出它的类型 `tensor<512xf16>`。

## Structured Op

很多 HFusion op 继承 `HFusionStructuredBase_Op`，并带有类似接口：

```text
DestinationStyleOpInterface
LinalgStructuredInterface
ReifyRankedShapedTypeOpInterface
```

这类 op 接近 linalg structured op：有明确输入、输出、迭代空间和 shape 推导能力。

它适合支撑：

- fusion
- tiling
- bufferization
- shape 推导
- auto schedule
- lowering 到 NPU kernel 或 library boundary

典型 structured op：

```text
hfusion.elemwise_binary
hfusion.elemwise_unary
hfusion.cast
hfusion.compare
hfusion.reduce_with_index
hfusion.arange
hfusion.gather
```

## 常见 Op

### elemwise_unary

一输入一输出，逐元素操作。

```text
%empty = tensor.empty() : tensor<128xf32>

%0 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>}
       ins(%arg0 : tensor<128xf32>)
       outs(%empty : tensor<128xf32>)
       -> tensor<128xf32>
```

语义：

```text
%0[i] = sqrt(%arg0[i])
```

来源可能是 `math.sqrt`、`linalg.generic` 或 `torch.aten.sqrt` 一类表达。

### elemwise_binary

二输入一输出，逐元素操作。

```text
%empty = tensor.empty() : tensor<128xf32>

%0 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
       ins(%x, %y : tensor<128xf32>, tensor<128xf32>)
       outs(%empty : tensor<128xf32>)
       -> tensor<128xf32>
```

语义：

```text
%0[i] = powf(%x[i], %y[i])
```

HFusion 也可以表达 tensor + scalar-like input：

```text
%0 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
       ins(%x, %cst : tensor<?x256xf32>, f32)
       outs(%out : tensor<?x256xf32>)
       -> tensor<?x256xf32>
```

这里不需要先把 scalar broadcast 成 tensor。HFusion op 本身已经记录了一个输入是 tensor、另一个输入是 scalar。

### cast

类型转换。

```text
%empty = tensor.empty() : tensor<512xf32>

%0 = hfusion.cast {round_mode = #hfusion.round_mode<rint>}
       ins(%arg0 : tensor<512xbf16>)
       outs(%empty : tensor<512xf32>)
       -> tensor<512xf32>
```

语义：

```text
tensor<512xbf16> -> tensor<512xf32>
round mode = rint
```

`LegalizeBF16Pass` 这类 pass 可能会生成这种形式。

### compare

比较操作，输出通常是 `i1` tensor。

```text
%empty = tensor.empty() : tensor<32xi1>

%0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
       ins(%a, %b : tensor<32xf32>, tensor<32xf32>)
       outs(%empty : tensor<32xi1>)
       -> tensor<32xi1>
```

语义：

```text
%0[i] = (%a[i] != %b[i])
```

可能来源：

```text
arith.cmpf une, %a, %b : tensor<32xf32>
```

### reduce_with_index

用于 `argmax / argmin` 这类同时需要 reduce value 和 index 的操作。

```text
%reduced:2 = hfusion.reduce_with_index {tie_break_left = true} <max>
    ins(%input : tensor<256x64xf32>)
    outs(%init_val, %init_idx : tensor<256xf32>, tensor<256xi32>)
    dimensions = [1]
    -> tensor<256xf32>, tensor<256xi32>
```

语义：

```text
沿第 1 维做 max reduce
同时返回最大值和最大值所在 index
```

这类 op 的 lowering 比普通 elementwise 更复杂，因为它涉及 reduce axis、并行规约、tie-break 规则和 index dtype。

## 转换关系

HFusion 常作为更通用 dialect 的 lowering 目标之一。

例如 arith compare：

```text
%1 = arith.cmpf une, %arg1, %arg2 : tensor<32xf32>
```

可以变成：

```text
%empty = tensor.empty() : tensor<32xi1>

%ret = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
         ins(%arg1, %arg2 : tensor<32xf32>, tensor<32xf32>)
         outs(%empty : tensor<32xi1>)
         -> tensor<32xi1>
```

转换后的表达更长，但信息更规整：

```text
op 类别：compare
compare function：vne
输入 tensor：%arg1, %arg2
输出目标：%empty
输出类型：tensor<32xi1>
```

常见转换入口：

```text
test/Conversion/ArithToHFusion/arith-to-hfusion.mlir
test/Conversion/MathToHFusion/math-to-hfusion.mlir
test/Conversion/LinalgToHFusion/linalg-to-hfusion.mlir
```

## 为什么更啰嗦

开头的最大值操作，在转换前只需写一行。

```text
%ret = arith.maximumf %arg0, %arg1 : tensor<512xf16>
```

类型已经给出了长度 512 和元素类型 `f16`，`arith.maximumf` 也已经规定了逐元素计算。多出来的 `outs` 有什么用？

[二元操作的转换规则](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/ArithToHFusion/ArithToHFusion.cpp#L114-L133)先调用 `tensor::getOrCreateDestinations`，再把两个输入和目的张量交给新操作。这样，后续 pass 通过 [`DestinationStyleOpInterface`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/include/bishengir/Dialect/HFusion/IR/HFusionStructuredOps.td#L38-L63) 就能找到与结果对应的目的操作数。比如改为对一段切片计算时，可以把目标切片作为 `outs`。能否复用它的存储，还要在 [bufferization](../mlir/compiler/memory/bufferization.md) 时检查读写冲突。`tensor.empty` 本身没有指定物理地址。

同一个 pass 也能生成 Linalg 操作。AscendNPU-IR 的 `37c6ebc3` 版本在 [`-convert-arith-to-hfusion`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/ArithToHFusion/ArithToHFusion.cpp#L554-L579) 中同时注册了[两组改写规则](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Conversion/ArithToHFusion/ArithToHFusion.cpp#L482-L516)。该版本的两个转换测试分别给出了下面的 FileCheck 预期。

- [`arith.addf`，`tensor<6x6xf32>`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/ArithToHFusion/arith-to-hfusion.mlir#L3-L9) 的预期是 `linalg.elemwise_binary`，取 `#linalg.binary_fn<add>`。
- [`arith.maximumf`，`tensor<512xf16>`](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/ArithToHFusion/arith-to-hfusion.mlir#L399-L405) 的预期是 `hfusion.elemwise_binary`，取 `#hfusion.binary_fn<maxf>`。

两种写法都引入了 `tensor.empty`，具体的 `fun` 则由各自方言定义。这个版本的 [HFusion `BinaryFn` 枚举](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/include/bishengir/Dialect/HFusion/IR/HFusionEnums.td#L62-L87)有 `maxf`，没有 `addf`。这一步把单个操作变成结构化形式，单看这一步还无法断定融合会省掉读写。若中间结果仍有外部使用者，合并以后也可能需要把它写回。可以对照[TVM 中返回中间值前后的三份调用程序](../tvm/03_graph_optimization.md#_4-如果调用者也要取走一个值)，再结合目标上的片上空间和搬运成本判断收益。

## 规范化和 Pipeline

HFusion 相关 pass 通常会继续做规范化，目标是减少后续 pass 需要处理的 IR 形态。

常见测试入口：

```text
test/Dialect/HFusion/hfusion-normalize-ops.mlir
test/Dialect/HFusion/hfusion-inline-brc.mlir
test/Dialect/HFusion/hfusion-normalize-slice-ops.mlir
test/Dialect/HFusion/ops.mlir
```

源码入口：

```text
include/bishengir/Dialect/HFusion/IR/HFusionStructuredOps.td
include/bishengir/Dialect/HFusion/IR/HFusionOps.td
lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp
```

`preProcess` 一类逻辑可以理解成把不同来源的表达整理成 HFusion 风格：分类清楚、输入输出明确、shape 可推导、后续可融合和可调度。

## 阅读检查项

看到一个 HFusion op，按下面顺序读：

```text
op 名字：elemwise_binary / cast / reduce_with_index
attrs：fun / round_mode / compare_fn / dimensions
ins：读哪些 value
outs：哪个目的操作数与结果配对，计算是否需要它的旧值
->：结果类型
```

检查一个 HFusion op 是否适合继续参与融合：

- 输入输出 shape 是否明确。
- dtype 是否与后续 op 兼容。
- scalar-like input 是否需要 broadcast 语义。
- reduce axis 是否明确。
- destination-style outs 是否能 bufferize。
- op attrs 是否足以还原原始语义。
- 后端是否支持对应 lowering。


[回到昇腾源码与案例](./index.md)
