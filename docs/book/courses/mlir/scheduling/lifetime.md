---
title: 句柄消耗、嵌套对象失效与替换跟踪
description: 比较分块后的三种失效和公共子表达式消除后的成功跟踪，区分句柄与对象身份。
keywords: handle invalidation、句柄失效、TrackingListener、transform.split_handle、transform.apply_cse、别名句柄
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Handles from './Handles.vue'
</script>

# 句柄消耗、嵌套对象失效与替换跟踪

被变换的程序在不断变化。若把操作句柄永久理解为第一条匹配到的 C++ 指针，那么第一次删除操作之后，调度就可能继续访问一个已经不存在的对象。

Transform 方言允许变换明确声明它会**消耗**哪个句柄。同时，解释器也能在一定条件下跟踪仍需使用的句柄所指对象的替换。下面两段脚本把这些情形分开。

## 分块同时影响哪些引用

[第一段脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/handles.mlir)故意匹配两次乘二操作，得到 `%consumer` 和 `%alias`。再进入同一模块找到乘二区域内部的 `arith.muli`，记为 `%child`。分块只接收 `%consumer`。

<Handles />

观察 [`tile_using_for` 的效果声明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L3106-L3114)。输入目标被消耗，生成的新句柄可以继续使用。为什么另两个句柄也不能再用？

- `%alias` 是另一次匹配的结果，仍关联同一个原操作。若只禁止使用名字 `%consumer`，换一个名字就可以继续访问被替换的旧对象。
- `%child` 指向原区域内部。即使新区域里也有一条乘法，原区域一旦被移除，旧子操作就没有独立于原父操作的寿命。

驱动只改动最后一次 `transform.print` 的操作数。打印 `%local` 能看到分块后的局部区域，换成上述三个旧句柄中的任何一个，[解释器都报告失效](../../../../../examples/mlir/tensor-compiler/scheduling/results/diagnostics.txt)。这些诊断依赖解释器运行时检查。不能把某次关闭检查以后没有报错理解成使用旧句柄合法。

## 两次加法合成一次，两个句柄却仍可用

[第二个输入](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/twins.mlir)恰好计算两次同类型、同操作数的整数加法，两个值都返回。[调度](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/track.mlir)匹配两条加法，用 `transform.split_handle` 将它们拆开。分别打印一次，对模块应用 `transform.apply_cse`，再按原顺序打印同两个句柄。

```text
打印顺序       %a     %b
消除之前       %0     %1
消除之后       %0     %0
```

[记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/track.txt)最后的函数也变成 `return %0, %0`。`%1` 的原定义已不存在，为什么第二个句柄还能打印？

这次变换接收的是根句柄，没有声明要消耗那两个加法句柄。改写器在把第二次加法替换为第一次的值时发出通知。[跟踪器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Transform/Interfaces/TransformInterfaces.cpp#L1292-L1355)可以从新值找到共同的定义操作。本例只有一个结果，新的定义操作与旧操作还同名，满足[寻找替代对象的条件](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Transform/Interfaces/TransformInterfaces.cpp#L1217-L1273)。于是仍然活跃的第二个句柄现在也指向保留下来的加法。

如果一个多结果操作被拆成来自几个不同操作的结果，SSA 的每条使用都可以有正确去向，却未必找得到一个能代表旧操作的替代者。跟踪规则与变换的失败约定此时就很重要。没有普遍的“永远自动更新”保证。

## 解释器知道的两种关系

调度文件里的 SSA 使用告诉我们，哪条指令将来还会读某个句柄。实际匹配建立的 H 才告诉我们，两个名字是否别名、一个对象是否嵌套在另一个内部。第一段程序里，每个旧名字在文本上都有合法的定义，出错的是它与当前被变换程序的关联。

[Lücke 等人在 CGO 2025 的论文](https://doi.org/10.1145/3696443.3708922)第 3.1 节把这种问题放在可变 IR 上讨论。回到两个实验，消耗目标时要尊重失效契约，需要保留关联时则有赖于改写通知和可识别的替代对象。二者共同决定了哪些调度片段可以安全地接起来。
