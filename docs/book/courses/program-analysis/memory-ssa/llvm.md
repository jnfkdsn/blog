---
title: LLVM 14 的 MemorySSA 打印结果与调用属性
description: 对照 noalias、readonly、writeonly 三种契约，解释使用节点的版本编号和 GVN 后保留下来的加载。
keywords: LLVM、MemorySSA、别名分析、noalias、readonly、writeonly、GVN、内存转发
---

# LLVM 14 的 MemorySSA 打印结果与调用属性

在[程序分析实验包](../../../../../examples/labs/index.md#program-analysis)的 `examples/program-analysis/memory` 运行 `sh compare.sh llvm`。输入一份是[条件写入](../../../../../examples/traditional/comparisons/llvm/memory-join.ll)，另一份是[改用外部调用](../../../../../examples/program-analysis/memory/calls.ll)。可直接打开 [LLVM 14 输出](../../../../../examples/program-analysis/memory/results/llvm.txt) 对读。每份输入都单独打印分析，然后从**原输入**再运行一次 GVN。

## 合流版本还在，读取已经越过合流

`read_after` 中先写 a，条件成立时写 b，最后读 a。`separate` 只在形参 a 上多一项 `noalias`。两份图都有下面三个节点。

```text
1 = MemoryDef(liveOnEntry)
2 = MemoryDef(1)
3 = MemoryPhi({entry,1},{write,2})
```

变化在最后一行。

<script setup>
import '../analysis-tables.css'
</script>

<div class="pa-results">

| 函数 | 读 a 的打印注释 |
|---|---|
| `read_after` | `MemoryUse(3) MayAlias` |
| `separate` | `MemoryUse(1) MayAlias` |

</div>

第一个函数里，不能越过可能改写 a 的第二个定义。我们的集合查询能返回两个候选，LLVM 这里把使用接到两路合流的节点 3。第二个函数可以直接接到定义 1。这个区别要读括号内的**版本号**。后缀 `MayAlias` 并没有重新回答“形参 a 和 b 是否互为别名”这个独立问题。

[LLVM 14 的参数约定](https://releases.llvm.org/14.0.0/docs/LangRef.html#parameter-attributes)对本次调用期间被修改的位置施加限制。在这个程序里，已经通过 a 写过该位置，不能同时通过并非基于 a 的 b 去写同一位置。约束涉及具体执行中发生的访问。不能把它简化为函数入口做一次指针数值不等测试，也不能用违反约定的调用判断优化是否正确。

## GVN 怎样保留需要重读的那条路

`read_after` 的输出里，直接进入 join 的边已经贡献了常数 7。写入分支却多出一次 `load`，在写 **之后** 从 a 读回。合流处出现的是普通整数 φ。

```text
%v = phi i32 [ %v.pre, %write ], [ 7, %entry ]
```

这是[部分冗余消除](../placement/checked.md)熟悉的形状。一条边已经有值，另一条边必须取得可以代表这次读取的值。`separate` 则可以两路都用 7。分析打印与优化结果彼此吻合，单凭这两次命令还无法确定该版 GVN 内部调用了哪一套分析。

## 用三个外部声明隔离调用的影响

把程序改成先给全局 `@cell` 写 7，调用函数，最后读 `@cell`。外部函数没有指针实参，但可以访问全局。只改变[函数属性](https://releases.llvm.org/14.0.0/docs/LangRef.html#function-attributes)。

`@look`、`@put`、`@opaque` 的声明依次为只读、只写和未指定。表中把 `MemoryUse`、`MemoryDef` 简写为 Use、Def。最后一列记录 GVN 后能否直接返回 7。

<div class="pa-results">

| 函数属性 | 调用 | 随后的读 | GVN |
|---|---|---|---|
| `readonly` | `Use(1)` | `Use(1)` | 7 |
| `writeonly` | `2=Def(1)` | `Use(2)` | 重读 |
| 未指定 | `2=Def(1)` | `Use(2)` | 重读 |

</div>

只读调用可以使用原来存入的 7，因而前面的写不能仅凭返回已化为常数就删除。只写与未知调用在这次读查询上结果相同。若改问调用本身有没有机会读出先前的值，两份声明提供的信息就不同。

[MemorySSA 文档](https://releases.llvm.org/14.0.0/docs/MemorySSA.html)还讨论了顺序约束、查询器和修改图时的维护。教学模型限定在顺序的普通内存操作，实际 LLVM 中能影响内存次序的操作也可能产生 Def。接下来用自己的查询结果做程序变换，逐项检查还缺哪些保证。
