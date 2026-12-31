---
title: 从 tosa.rescale 到可执行的整数加法
description: 在两次转换之间定位标量缩放，沿整数指令核对位宽，并用精确分数检验全部输入对。
keywords: tosa.rescale、tosa.apply_scale、量化整数加法、零扩展、符号扩展、整数后端、量化、量化加法
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# 从 tosa.rescale 到可执行的整数加法

打开[整数版本](../../../../../examples/mlir/domains/integer.mlir)，输入已经是两段 `memref<256xi8>`。每段的第 $i$ 个字节组成一对。前半段的 `linalg.generic` 把两码分别零扩展为 `i32`，相加再减 256。它交出一个有正有负的张量，每个元素都是上一节的 $n$。

这段程序是按数值要求手写的。和[量化类型实验](./casts.md)相比，这里多做了一项设计决定。将两个输入的单位换成输出的单位，需要多大的中间类型、怎样的乘数和移位量，都已经选好了。

## 数值能算对，转换模式也允许吗

上一节的算式很自然地引出一个想法。用一次 `tosa.rescale` 接收 `i32` 的 $n$，设置乘数 24576、移位量 14、输出零点 128，直接交付无符号八位码。把[这一条操作](../../../../../examples/mlir/domains/outside.mlir)交给 `mlir-opt`，连 `--tosa-validate='strict-op-spec-alignment=true profile=bi'` 也会[放行](../../../../../examples/mlir/domains/results/codes.txt)。

但翻开[这个版本的操作定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tosa/IR/TosaOps.td#L1925-L1948)，支持表列出了有符号 32 位到有符号 8 位、有符号 8 位到无符号 8 位。第一种的输出不能直接改成无符号。[TOSA 1.0.2 的 RESCALE 规则](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html)也明确排除了 `i32` 输入搭配 `output_unsigned=true`。这里用规范核对类型组合。书中的语法和工具行为以 MLIR 20.1.8 为准，整个函数还使用了 Linalg 和缓冲化操作，不能当作纯 TOSA 交换文件。

因此要另找一条能用表内模式表示的路径。令 $t=R(3n/2)$。把输出区间整体向左平移 128，两个端点从 $0,255$ 变成 $-128,127$。平移保持大小关系，于是

$$
\operatorname{clip}(t+128,0,255)
=\operatorname{clip}(t,-128,127)+128.
$$

其中 $\operatorname{clip}(x,l,h)$ 表示把 $x$ 限制在 $[l,h]$。第一个操作先在中心化的坐标里限幅，所得结果一定能由有符号八位数表示。第二个操作再平移原点。

```mlir
%s = tosa.rescale %n {
  input_zp = 0 : i32, output_zp = 0 : i32,
  multiplier = array<i32: 24576>, shift = array<i8: 14>,
  scale32 = false, double_round = false, per_channel = false,
  output_unsigned = false
} : (tensor<256xi32>) -> tensor<256xi8>
%r = tosa.rescale %s {
  input_zp = 0 : i32, output_zp = 128 : i32,
  multiplier = array<i32: 16384>, shift = array<i8: 14>,
  scale32 = false, double_round = false, per_channel = false,
  output_unsigned = true
} : (tensor<256xi8>) -> tensor<256xi8>
```

这里的 `array<i32: …>` 是这个版本 MLIR 存放乘数属性的格式。选择 `scale32 = false` 后，乘数仍按上一节的 16 位范围选取。

两个输入零点都是 0，因为传入两步的数都是相对于原点的偏移。两次都关闭双重舍入，整张表各自共用一对乘数和移位量。第二步乘数与分母相同，$R(k)=k$ 对每一个整数 $k$ 都成立。这里没有第二次精度损失。如果第一步改用了粗一些的格点，单靠最后一次限幅就无法得到这个保证。

## 先展开张量，再展开标量

执行 `tosa-to-linalg` 后，[两个新的标量区](../../../../../examples/mlir/domains/results/scale.mlir)里各留下一条 `tosa.apply_scale`。前后的指令表明 [Rescale 转换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L1165-L1345)已经确定了遍历方式、零点处理和限幅。乘法究竟在哪种宽度下做，仍被标量操作包着。

带上 `tosa-to-arith{include-apply-rescale}` 再运行一次。[算术展开](../../../../../examples/mlir/domains/results/integer-arith.mlir)里有三次值得停下来的扩展。

| 位置 | 指令 | 要保留的数值 |
|---|---|---|
| 最初相加 | `extui` 从八位到 32 位 | 输入码 255 保持 255 |
| 第一次缩放 | `extsi` 到 64 位，随后 `muli` | 让负的 $n$ 保持负值 |
| 第二次缩放的入口 | `extsi` 从八位到 32 位 | 第一步得到的 `0xff` 表示 $-1$，加回零点应得 127 |

两次缩放中都能找到 `shli` 与 `shrui` 从 1 构造舍入偏置 8192，再由 `addi` 和 `shrsi` 实现带偏置的算术右移。商可以安全缩回 32 位，最后用 `maxsi`、`minsi` 在各自的区间内限幅，才截为八位。这与[通用缩放模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToArith/TosaToArith.cpp#L59-L118)一致。

## 用精确分数检验整数加法的舍入与限幅 {#给整数实现一个独立的裁判}

[宿主程序](../../../../../examples/mlir/domains/native.py)把 $u$ 固定成一整行，让 $v$ 从 0 取到 255，调用一次编译后的共享库。遍历 256 行，覆盖全部 65,536 对输入。参考端用精确分数分别解码，做实数加法，最后在输出格点上舍入并限幅。它不使用实现中的乘数、移位或整数扩展。

[对照结果](../../../../../examples/mlir/domains/results/codes.txt)全部一致。容易误判的是 $u=131,v=128$。加数确实代表零，输出却为 133。输入 131 代表 $9/8$，落在输出的 132 和 133 正中间，按约定选了 133。这里应当保持的是按输出规则重新编码的值。要求字节始终不变，反而会拒绝正确实现。

这个穷举覆盖了固定参数下单个位置的输入码对。每一对只在一种排列里运行过。它没有穷举整张量，也无法替别的量化轴、近似尺度和舍入方式作保证。接下来连“每个位置都有一个输入码”这个前提也要重新考虑。稀疏格式可以让一个位置根本不占用数据槽。
