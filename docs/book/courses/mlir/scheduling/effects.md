---
title: 变换操作的句柄效果与三种执行结果
description: 沿 apply 和 getEffects 追踪成功、可抑制失败、确定失败后允许继续使用的状态。
keywords: MemoryEffectsOpInterface、TransformResults、TransformState、silenceable failure、definite failure、句柄消耗
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 变换操作的句柄效果与三种执行结果

把待分块目标换成 `linalg.matmul`。上一节的 `accepts` 会在改动程序之前拒绝它。现在有两个可以分别检查的问题。原来的矩阵乘法还在不在？拿着刚才的输入句柄，还能不能再次匹配它内部的操作？

[原脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/suppress.mlir)抑制这次失败后直接结束，输出里还找得到原乘法。[实验驱动](../../../../../examples/mlir/tensor-compiler/scheduling/check.py)另生成一份 `failed-target` 变体，在结束前用原句柄 `%p` 再做一次匹配。这次得到[句柄失效的诊断](../../../../../examples/mlir/tensor-compiler/scheduling/results/diagnostics.txt)。关键在调度指令声明了什么效果。

## 两种资源上的读写

[扩展操作](../../../../../examples/mlir/tensor-compiler/scheduling/tile.cpp)同时实现 `TransformOpInterface` 和 `MemoryEffectsOpInterface`。后者在这里用来说明一次变换怎样访问解释器维护的状态与被变换程序。

```cpp
consumesHandle(getTargetMutable(), effects);
producesHandle(getOperation()->getOpResults(), effects);
modifiesPayload(effects);
```

第一行声明要读并消耗目标关联，第二行声明产生两份新关联，第三行说明这条操作可能改写被编译的程序。没有一行在判断矩阵 A 本身可否写入，那是[缓冲化模型](../buffers/interface.md)的职责。

效果声明描述调用契约。调用者不能因为这次恰好没进改写分支，就擅自把第一行降为只读。若希望先探测能否分块，再决定是否消耗目标，可以把探测设计成单独的只读操作。

## 成功时如何交出两个结果

`apply` 通过 `state.getPayloadOps(getTarget())` 取得当前关联的对象。数量必须为 1。检查块大小和目标之后，用解释器提供的 `TransformRewriter` 调用公共分块函数。这样解释器能接到改写通知。

```cpp
results.set(cast<OpResult>(getLocal()), {h->local});
results.set(cast<OpResult>(getInner()), {h->inner});
return DiagnosedSilenceableFailure::success();
```

这里 `getLocal()` 是调度 IR 中第一项结果，`h->local` 是矩阵程序里刚生成的操作。在两边之间建立对应，下一条指令才能通过 `%local` 找到它。

## 什么情况允许上层继续

本实现把不满足前提的情况放在改写之前处理。零个或两个目标、非正块长、把矩阵乘法交给整数映射专用变换，均返回**可抑制失败**。外层可以传播诊断，也可以按组合规则处理。

一旦公共函数开始创建循环和切片，后续执行失败或者返回结构不符合约定，扩展没有证明中间状态还能安全使用。此处选择**确定失败**，立即停止。判定的依据在于实现能够给继续执行提供什么保证。失败发生得晚，并非类型系统自动替它选择了这一类别。

两类失败都能在真实脚本中遇见。第 49 章把两个循环交给只接受一个容器的融合操作，触发的是[确定失败](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L959-L969)。容器数量正确却找不到要融合的生产者，则是[可抑制失败](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L998-L1008)。同一条调度操作也可以有不同的失败出口。

## 一次失败之后再读旧句柄

沿[解释器的处理顺序](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Transform/Interfaces/TransformInterfaces.cpp#L944-L1004)往下读。确定失败直接返回。可抑制失败时，尚未设置的结果先补成空关联，然后仍按声明移除已消耗的输入关联。最后更新结果状态。

实验让 `%p` 关联矩阵乘法，执行 `tile_map %p`，在允许抑制失败的序列里紧接着用 `%p` 做匹配。[`failed-target` 记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/diagnostics.txt)给出了失效错误。若需要重新选择矩阵乘法，应从仍然有效的外层范围重新匹配。**操作没有被删除、某个句柄仍可使用、整个调度可以恢复原状**，是三个需要分别判断的命题。
