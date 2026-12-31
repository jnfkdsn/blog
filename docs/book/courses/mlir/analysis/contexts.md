---
title: 上下文不敏感分析为何会混合不同调用点的信息
description: 为恒等函数加一个调用者，沿着共用形参与返回格找出精度损失的位置。
keywords: 上下文不敏感、上下文敏感、实参合流、函数摘要、过程间分析、上下文敏感性、调用摘要
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import CallMerge from './CallMerge.vue'
</script>

# 上下文不敏感分析为何会混合不同调用点的信息

<span id="同一个被调函数为什么会混入另一次调用的事实"></span>

`@inner` 里有一条限幅。即使合流弄丢了一些输入信息，它仍能把范围重新限制住。把函数换成最简单的恒等函数，反倒更容易看清调用分析的精度。

```mlir
func.func private @id(%v: i32) -> i32 {
  return %v : i32
}
```

调用者 `@small` 只传入 20，`@large` 只传入 120。两个调用者都把 `@id` 的返回值记作 `%r`。看[原程序](../../../../../examples/mlir/scalar-compiler/analysis/inputs/calls.mlir)里 `@small` 的最后几步。

```mlir
%r = func.call @id(%s) : (i32) -> i32
%cmp = arith.cmpi slt, %r, %k : i32
%bit = arith.extui %cmp : i1 to i32
return %bit : i32
```

这里 `%s` 是 20，`%k` 是 100。`@id` 返回的 20 成了 `%r`，`@small` 自己交给上层的却是比较结果 1。`@large` 中相应的两个数是 120 和 0。试着在图中移除 `@large`，再公开 `@id`。观察哪一个数始终没变，哪一项分析结论随之改变。

<CallMerge />

## 不同调用点的信息在哪里合流 {#第一个丢失区别的位置}

先只保留 `@small`。`@id` 私有，已知的实参只有 20，格状态为 $B$。第零个返回操作数就是形参 `%v`，所以调用结果也是 $B$。[实际对照](../../../../../examples/mlir/scalar-compiler/analysis/results/scope-of-call.txt)里删掉最后一个函数后，`small` 一行出现 `proved`。

加回 `@large`，两次调用分别有自己的结果值。可是被调函数体只有一个块参数 `%v`。查格时用的键是这个参数和状态类型，没有调用点。两份实参在这里合并，得到 $B\sqcup\top=\top$。再沿 `return %v` 传给两处调用，得到两个 $\top$。两次返回虽然知道该去哪里，却都只拿到一份已经合并的答案。

如果把 `@id` 改成对外公开，即使当前文件里仍只有一个调用点，分析也得考虑外部调用者。本版本的[初始化](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L136-L185)会为公开符号登记未知来源。只枚举文件里的直接调用，覆盖不了这个接口的所有合法用法。

## 用函数摘要保留不同调用点的输入差异 {#比为每个调用点复制一份分析更便宜的办法}

恒等函数可以用一个很短的摘要表示。设 $X$ 是某次调用传入的抽象值，它的输出就是

$$
S_{\rm id}(X)=X .
$$

先合并再求摘要会给两处同一个 $S_{\rm id}(B\sqcup\top)$。若在各个调用点分别应用这个摘要，`@small` 取 $S_{\rm id}(B)=B$，`@large` 取 $S_{\rm id}(\top)=\top$。函数定义仍只有一份，保留下来的是**输入与输出之间的关系**。

更复杂的函数可能要跟踪参数间的关系、访问过的内存，还可能递归调用自己。逐调用点区分状态、复用一个带参数的摘要、先做内联，都有不同的实施代价。本例的 `Forward` 没有为 `@id` 实现这种按实参求值的摘要。[第 34 章的库函数摘要](../conversion/library.md)则会给出对所有输入都成立的返回上界。这里能由实验确认的损失发生在共用形参的合流处。

回到开头的比较。已经可以用同一份值分析穿过跳转、区域和调用。接下来若想用结论减少程序里的工作，还得说清究竟想删哪条操作，哪些事情必须继续发生。
