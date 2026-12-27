---
title: 合法化图与转换模式的候选排序
description: 从一条直接路径和一条经过中间操作的路径推导深度，再看驱动器实际知道哪些边。
keywords: 合法化图、buildLegalizationGraph、PatternBenefit、getGeneratedOps、成本模型、递归合法化
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 合法化图与转换模式的候选排序

`my.limit` 既可以直接展开成整数运算，也可以先生成 `my.clamp`。后者的结果已经是 `i32`，但它本身仍是非法操作。若只允许模式一步生成最终形式，编译器就得复制一份 `my.clamp` 的实现。

让驱动器在模式成功之后继续处理新生成的操作，就有了下面两条可用路径。第三条用来测试搜索。

```text
limit ──────────────────→ constant, maxsi, minsi
      ├→ clamp ─────────→ constant, maxsi, minsi
      └→ opaque_clamp    （该目标禁止，且没有后续规则）
```

在 [read.mlir](../../../../../examples/mlir/scalar-compiler/conversion/inputs/read.mlir) 上分别选 `--course-path=direct` 和 `staged`。后者的[日志](../../../../../examples/mlir/scalar-compiler/conversion/results/paths.txt)多了一行 `try clamp -> arith`，两条路径产生的最终文本相同。

## 进入模式搜索前还有一次折叠

如果对一条不合法的操作还没试过任何模式，能直接把它处理掉吗？[驱动器的入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2024-L2069)先查目标与忽略状态，再尝试 [fold](../rewriting/fold.md)，之后才轮到合法化模式。

把[第 30 章的往返](../../../../../examples/mlir/scalar-compiler/conversion/inputs/roundtrip.mlir)直接交给 `--course-convert`，先别用专门的消解 Pass。第一条把 `i32` 变成范围值，单看它找不到可以复用的范围值。完整转换在这里就失败。部分转换允许它留下，因此还有机会走到第二条。第二条的输入正是第一次转换的结果，[操作的折叠实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/BuiltinDialect.cpp#L208-L232)能沿定义找到原整数，直接把它交给返回。

看[三份记录](../../../../../examples/mlir/scalar-compiler/conversion/results/fold.txt)。分析模式依次报告 `no` 和 `yes`，部分转换里仍有第一条无人使用的临时操作，专门的 [reconcile](./casts.md) 才让两条都消失。没有 `try` 日志也可能已经改写。现在回到无法这样折叠的限幅，看看怎样决定先试哪条规则。

## 图上的一个候选为什么需要所有后继

设每条模式声明了它可能生成的操作名。某条模式生成了加法**和**乘法，就得两者都能处理。反过来，同一根操作有两条模式，只要其中一条可行，就有一条出路。这是图上两种不同的依赖。

在根和产物都已知、没有环、合法性静态确定的简单情形，可以从已被允许的操作开始反推。合法操作的深度记为 0。若模式 $p$ 的产物集合为 $G(p)$，按下面的式子估计最长的一条后续依赖，再在同根模式中选择较短者。

$$
d(p)=1+\max_{u\in G(p)}d(u),\qquad
d(v)=\min_{p\text{ 改写 }v}d(p).
$$

空产物的最大值在此取 0。没有任何出路的非法操作不参与有限深度的选择。于是直接展开的深度为 1，经过 `clamp` 的深度为 2。创建四条并列的整数操作没有把深度变成 4。

20.1.8 的 [合法化图构建](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2336-L2410)会在能分析依赖时通过工作表重新考虑上游候选。遇到没有特定根的模式时，这种筛选受限。随后[排序代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2440-L2517)先看估计深度，再看较大的 `PatternBenefit`。有环或者需要运行时判断的图不能直接照这两条式子当作可达性证明。

## 画在纸上的边不一定在元数据里

看 [Trial 和 LowerLimit](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp)。这两个 C++ 模式没有把函数体里会创建的操作名传给 `getGeneratedOps()` 所读的元数据。驱动器不会为了建图就执行一遍任意 C++。所以纸上的第三条死路并没有提前被筛掉，两条候选按相同的估计深度参与排序。

在 `try` 配置中，`Trial` 的收益是 2，直接展开的收益是 1。实际先尝试的正是第三条路。到这里才有了具体的 `my.opaque_clamp` 实例，驱动器得决定刚才的成功还能不能算数。
