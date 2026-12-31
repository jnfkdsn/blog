---
title: 两次读取之间的写入与 CSE 的精度
description: 用七组相同的读取对照别名查询、递归效果和真正影响 CSE 的判定。
keywords: 读取复用、MemoryEffects、getEffectsRecursively、别名分析、ModRef
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import ReadBarrier from './ReadBarrier.vue'
</script>

# 两次读取之间的写入与 CSE 的精度

[第 22 章](./modref.md)留下了一个正例。`@fresh` 的两块局部存储互不重叠。两次读 `%p[0]` 之间只写 `%q[0]`，查这个写入对 `%p` 的影响，得到 `NoModRef`。

```mlir
%a = memref.load %p[%i] : memref<2xi32>
memref.store %v, %q[%i] : memref<2xi32>
%b = memref.load %p[%i] : memref<2xi32>
%s = arith.addi %a, %b : i32
```

在这里，两个局部分配仍然有效，`%i` 固定为零，访问的是普通、已初始化的元素。若第二次读取改用 `%a`，返回值仍然是最初写入 `%p[0]` 的数加上它自己。可是[运行 CSE 后的 IR](../../../../../examples/mlir/scalar-compiler/analysis/results/cse.mlir)里两次读取都在。

## 别名查询能排除的写入，CSE 也能排除吗 {#从七行差异缩小查找范围}

下表只计每个函数里剩下的 `memref.load`。左边用随书工具对[输入](../../../../../examples/mlir/scalar-compiler/analysis/inputs/loads.mlir)做[查询](../../../../../examples/mlir/scalar-compiler/analysis/results/memory.txt)，右边把同一输入单独交给 MLIR 20.1.8 的 `--cse`。

| 函数 | 中间操作 | 对 `%p` 的 ModRef | 剩余读数 |
| --- | --- | --- | ---: |
| `same` | 写回同一元素 | Mod | 2 |
| `other_index` | 改写同一数组的元素 1 | Mod | 2 |
| `args` | 写另一个形参所指的元素 | Mod | 2 |
| `fresh` | 写另一个新分配的数组 | NoModRef | 2 |
| `quiet` | 只做加法 | NoModRef | 1 |
| `nested` | 条件成立时在区域里写 | ModRef | 2 |
| `call` | 外部调用 | ModRef | 2 |

先对比 `fresh` 和 `quiet`。对目标对象的查询结果一样，实际复用情况却不同。再看 `other_index`，只看到整个 `memref` 的人和知道两个常量下标的人也会作出不同判断。这里至少有三个不同精度的问题。

1. 中间有没有写任何地方的操作？
2. 有没有操作可能写 `%p` 涉及的存储？
3. 有没有操作可能改到这次读出的那些字节？

在这个顺序执行、对象始终有效的小程序里，排除第一种情况也就排除了后两种。反过来，`fresh` 能排除第二种，`other_index` 可以靠下标和布局排除第三种，两者都排除不了第一种。

## 沿 CSE 源码追查阻止加载复用的写入 {#顺着实际调用走到停止的位置}

[`simplifyOperation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp#L245-L271) 对带内存效果的候选有一条窄路。操作必须提供内存效果接口且只有读效果。在表达式表中命中后，旧操作和新操作还必须处于**同一个块**。接着调用 [`hasOtherSideEffectingOpInBetween`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp#L178-L221) 扫描中间的操作。把缓存略去，核心判定如下。

```text
对区间内每条操作 op
    effects = getEffectsRecursively(op)
    若无法取得效果，停止复用
    若有一项是 Write，停止复用
允许复用
```

这里没有拿写入目标和读取目标再调用一次别名分析。因此 `fresh` 遇到写就停。`quiet` 的加法可以通过。`nested` 的写藏在 `scf.if` 中，递归取得的效果仍然包含这次写。`call` 无法取得足够信息，也会挡住复用。最后两行即使结果一样，调试时也应分别查有没有报告写、有没有办法取得效果。

<ReadBarrier />

`NoModRef` 是对指定对象的一项回答。它不会自行改变另一个 Pass 里选择的判定。若要让读消除利用它，得在扫描区间时带上当前读的位置，逐次排除干扰，连缓存也得重新审视。一次写 `%q` 对读 `%p` 可以放行，对读 `%q` 就要拦下。把一次“中间安全”的结论按块无条件复用会出错。

这组对照只处理普通顺序读写。对象释放、并发可见性、设备寄存器等还需要各自的语义条件。上面的扫描描述了这个版本在这批 IR 上的执行路径，不宜直接当成通用的内存等价判据。
