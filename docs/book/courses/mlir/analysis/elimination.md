---
title: 从无用结果到整段区域的死代码消除
description: 检查 CSE 中的局部 DCE 如何处理有符号除法、外部调用和嵌套读写。
keywords: DCE、死代码消除、isOpTriviallyDead、HasRecursiveMemoryEffects、未定义行为
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 从无用结果到整段区域的死代码消除

[`@unused`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/motion.mlir) 没有两条重复的表达式。运行一次 `--cse`，它却变短了。

```mlir
func.func @unused(%x: i32, %d: i32) -> i32 {
  %ignored = arith.divsi %x, %d : i32
  %seen = func.call @outside(%x) : (i32) -> i32
  return %x : i32
}
```

两项计算的结果都没有人读。[输出](../../../../../examples/mlir/scalar-compiler/analysis/results/dead.mlir)中只剩调用和返回。若只统计除法从一条变成零条，很容易把这次变化也归到公共子表达式消除上。

在 [`simplifyOperation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp#L223-L241) 里，查询表达式表之前就已经调用了 `isOpTriviallyDead`。它走的是一条局部死代码消除（DCE）路径。这里没有寻找另一份商，也没有证明函数入口不可达。

## 删除一次除法要保证什么

先假设输入是 6 和 2。商 3 没有任何用途，留下与删去都返回 6。两种程序还都会把 6 交给 `outside` 一次。实验用的宿主会记录这个数，所以删掉调用虽然不改返回值，却把事件序列从 `[6]` 改成了 `[]`。即便不看宿主源码，编译器也没有得到允许删除这项外部行为的承诺。

再把输入推广到任意有定义的有符号除法。每次计算商都正常结束，不写内存，商没有用途。上述推理逐次成立。剩下的除零和最小有符号整数除以负一，在这里的 `arith.divsi` 语义下属于未定义行为。对于这些输入，源程序没有要求目标保留某一次具体的报错。若另一门语言规定除零必须抛出可捕获异常，直接套这条删除规则就会丢失观察。这也是[第 11 章讨论效果和推测执行](../rewriting/speculation.md)时要先确定语义的原因。

## 两个都没有返回值的条件区域

再看 [`@discard`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/reuse.mlir)。两段条件计算都没有 SSA 结果，`use_empty()` 对两者都为真。

```mlir
scf.if %c {
  %unused = memref.load %p[%i] : memref<2xi32>
}
scf.if %c {
  memref.store %v, %p[%i] : memref<2xi32>
}
```

假定调用者给出有效的普通数组，之后还能读取它。第一个区域中的读取无人使用。第二个区域即使不交出一个 SSA 值，也可能改变调用者下次读到的内容。运行后[仅保留了第二个条件区域](../../../../../examples/mlir/scalar-compiler/analysis/results/reuse.mlir)。

打开 [`SideEffectInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/SideEffectInterfaces.cpp#L35-L126)。在外层，`isOpTriviallyDead` 检查结果都没有使用，再调用 `wouldOpBeTriviallyDead`。[后者](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/SideEffectInterfaces.cpp#L308-L314)还要保护终结操作、符号等有特殊职责的对象。对这里的 `scf.if`，继续进入内部的效果检查。

- 遇到递归效果标记时，把嵌套块也纳入检查。仅有普通读可以通过，写入外来存储通不过。没有可用的效果说明也不能直接放行。
- 检查整个区域能否消失时，区域内部的无效果终结操作可以和整个结构一起消失。单独把仍在使用的区域的终结操作擦掉却会破坏结构。
- 源码还专门处理操作自己分配、通过自身结果标识的存储。不能从这段特例推出“只要是局部分配，对它的所有写都无用”。

第一项例子中的外部调用是返回一个不用的值，第二项中的写根本没有返回值。两条操作对调用者仍可能产生影响。反过来，可能遇到未定义行为的除法在当前路径上可以被删，却未必能被移到一条新路径上。
