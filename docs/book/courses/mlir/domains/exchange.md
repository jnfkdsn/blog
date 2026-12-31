---
title: 跨工具交换中的解析、验证与合法化
description: 把同一模块分别交给通用解析器、注册了 StableHLO 的读取器和 CPU 执行路径。
keywords: 图导入、StableHLO、VHLO、portable artifact、方言注册、合法化、参考解释器
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# 跨工具交换中的解析、验证与合法化

下面两行在文件里都叫 `stablehlo.broadcast_in_dim`。一行属于正确的程序，另一行让长度 3 对应长度 2。用随书的 `mlir-opt` 配合 `--allow-unregistered-dialect` 和 `tosa-to-linalg` 处理它们，命令都能成功退出。两行也都原封不动地留在输出里。

```mlir
%0 = "stablehlo.broadcast_in_dim"(%arg1) <{broadcast_dimensions = array<i64: 1>}>
     : (tensor<3xf32>) -> tensor<2x3xf32>
%0 = "stablehlo.broadcast_in_dim"(%arg1) <{broadcast_dimensions = array<i64: 0>}>
     : (tensor<3xf32>) -> tensor<2x3xf32>
```

这两行摘自[两次独立的运行](../../../../../examples/mlir/domains/results/graph.txt)。接收方究竟完成了哪一步？

## 能把文本读成操作

[简写形式](../../../../../examples/mlir/domains/results/matrix.mlir)里出现 `dims = [1]`。解释这段语法需要操作自己的解析器。随书的 LLVM 20.1.8 构建没有注册 StableHLO，允许未知方言也读不了这种写法。

[通用形式](../../../../../examples/mlir/domains/results/generic.mlir)把操作名字、操作数、属性或性质、输入输出类型放在统一的位置。开启上述选项，工具能建出一个对象，连它的使用关系也能保存。此时它知道属性中有个整数，却不知道这个整数应该与哪一轴的长度一起检查。把错误的那行交给已注册的读取器，才会看到上一节的维度诊断。

## TOSA 转换结束后还允许留下哪些操作 {#能转换到什么集合}

再看命令的后半段。`tosa-to-linalg` 接受带有其他方言的函数，它的任务是处理所覆盖的 TOSA 操作。这里既没有 StableHLO 的转换规则，也没有要求输出只能含某个后端接受的操作。这也就解释了两条广播为什么都留了下来。

若正在编写一个只接受静态浮点逐元素计算的后端，可以明确要求输入块的广播和加法全部消失，并要求生成的映射、类型、区域操作都在后端的支持范围内。此时残留一条未知广播就是失败。第 27 章的[转换目标](../conversion/target.md)给这种要求提供了写法。即便完全合法化，轴选错的方阵仍能通过。合法化能检查剩余表示是否受支持，变换前后的含义还要另证。

## 给版本化制品找一个真实的接收方

第 61 章讨论过[文件版本和方言版本](../tools/compatibility.md)。这里实际交换一次 StableHLO。`jaxlib 0.7.2` 所带库报告当前版本为 `1.13.0`，写入时选择目标 `1.10.0`。在[独立的 CPU 实验](../../../../../examples/mlir/domains/exchange.py)中，核心步骤如下。

```python
blob = hlo.serialize_portable_artifact(module, "1.10.0")
with ir.Context() as reader:
    hlo.register_dialect(reader)
    decoded = hlo.deserialize_portable_artifact(reader, blob)
    decoded.operation.verify()
    result, = hlo.eval_module(decoded, inputs)
```

`inputs` 是用原数组构造的稠密元素属性。写出接口把当前程序转换为目标版本能表示的形式。读回时，兼容性接口负责恢复当前表示。StableHLO 的[兼容性说明](https://openxla.org/stablehlo/compatibility)给出了版本范围、支持的特性和适用条件。把打印出的任意文本交给另一份 `mlir-opt`，并没有使用这套协议。

本次的[读回文本](../../../../../examples/mlir/domains/results/restored.mlir)和写出前相同。更有用的核对是取三个输入，在新上下文里解释读回的模块，再分别与原始 JAX 降低结果的 CPU 编译执行、按轴取数的数组参考值比较。[三方数值相符](../../../../../examples/mlir/domains/results/exchange.txt)。原始 CPU 编译没有读取这个制品，读写两端也用的是同一份库。要声称某个旧版部署引擎可用，仍需要把制品真正交给那一版引擎。

回看这次交换，能完整传递“按哪一列取数”，是因为输出轴的含义、保存方式、读取逻辑和最后的使用者都能对应起来。下一章把形状和下标全部固定，换掉元素类型。同样的一个字节，接收方若少读一个参数，连它是不是零都会判断错。
