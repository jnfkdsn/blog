---
title: ModRef 查询与加载复用的充分条件
description: 从单个操作对一个对象的影响，推出两次读取之间需要排除的干扰。
keywords: ModRef、MemoryEffectOpInterface、LocalAliasAnalysis、加载消除、内存版本、读写集合
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# ModRef 查询与加载复用的充分条件

把中间的 store 换成 `func.call @touch(%p)`。函数声明没有告诉我们它会不会写。逐个比较两个已知 memref 的别名，已经不足以描述问题。现在想问的是**执行一条操作，可能怎样访问指定对象**。

## 合并读写效果

[`AliasAnalysis::getModRef`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/AliasAnalysis.h)接收操作和位置。把结果看成两个可能性就很容易使用。`Ref` 允许读取，`Mod` 允许修改，两者都有就是 `ModRef`，两者都没有是 `NoModRef`。它们描述保守估计。若只关心有没有写入的可能，应查 `isMod()`。只比较结果是否等于 `Mod` 会漏掉 `ModRef`。

沿着本版本的[局部实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/AliasAnalysis/LocalAliasAnalysis.cpp#L361-L408)读一次 `@fresh`。它从 store 取得写效果。这项效果指向新分配的 `%q`，和要查询的 `%p` 不别名，可以略过。最后没有效果落在 `%p` 上，返回 `NoModRef`。改成 `@args`，它不能排除别名，就必须把写计入。

```sh
"$opt" inputs/loads.mlir --course-memory
```

后面还有三组[报告](../../../../../examples/mlir/scalar-compiler/analysis/results/memory.txt)。普通整数加法给出 `NoModRef`。看不到实现的调用给出 `ModRef`。带条件 store 的 `scf.if` 也给出 `ModRef`。最后一组值得单独核对。这个局部实现碰到依赖嵌套效果的操作，会直接返回保守答案。即使人能从这段区域里读出“可能写，里面没有读”，也不能把这个更强的结论算到查询头上。

## 从一条操作推广到两次加载之间

限定在单线程、普通非易失读取、有效且生存期不变的内存中。两次读取取完全相同的字节，解释成相同的类型。第一次读出的标量在第二处可用。记读取范围为 $R$，两次读取之间每个可能执行的操作 $o$ 的写范围为 $W(o)$。一个足够的条件是

$$
\forall o,\quad W(o)\cap R=\varnothing.
$$

为什么只查中间？第一次读取给出当时 $R$ 中的内容。沿一条实际路径，经过一个与 $R$ 不相交的写，$R$ 里的每个字节都保持原值。对中间的操作依次使用这个结论，便得到第二次读取的内容。所有可能路径都满足，才可以把第二次读出的值换成第一次的。一个可能绕回来的循环，也必须覆盖它的回边。

`getModRef(o, p)` 排除了对整个对象的修改时，当然也排除了对其中第零个元素的修改。反过来查到 `Mod`，还可以进一步比较下标，或者证明写回原值。这就是上节中两行 `MustAlias` 仍能有不同结论的原因。

## 没有写入就能保证缓冲区仍然有效吗 {#哪些前提必须另查}

当前局部实现遍历效果时会跳过分配和释放。若把一条释放放在两次读取之间，不能从“没找到写”推出对象仍然有效。并发写入、同步、设备可观察的读取等也超出了这段逐步保持字节的证明。想删掉第二次读取本身，还得确认没有必须保留的观察。

到第 25 章，我们会把同一组函数交给真正的 CSE，检查它采用了哪些判据。眼下先留住一个区别。这里要证明的是**从一个位置到另一个位置之间保持了什么**。若只想知道一个已经定义的整数能取哪些值，沿途其他操作并不会改写这个 SSA 整数。这样的事实可以直接记在值上。
