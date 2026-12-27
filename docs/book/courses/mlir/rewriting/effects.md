---
title: 内存效果接口中的资源、对象与阶段
description: 从一次重叠复制推导读写次序，沿递归效果查出区域里隐藏的写入。
keywords: MemoryEffectOpInterface、EffectInstance、Resource、HasRecursiveMemoryEffects
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 内存效果接口中的资源、对象与阶段

考虑一条从头到尾把输入的绝对值写到输出的操作。输入和输出长度都是 2，底层却可能共用一块存储。初值为 `[−3, 5, 0]`，输入覆盖前两格，输出覆盖后两格。

若先把输入全部读出，再写结果，最后是 `[−3, 3, 5]`。若先处理下标 0，第一笔写入会把中间的 5 改成 3。再处理下标 1，最后就变成 `[−3, 3, 3]`。两种执行都读了输入，也都写了输出。

## 用一组效果描述一个操作

现在规定这条操作接受重叠，按第一种方式执行。操作定义者可以通过 `MemoryEffectOpInterface` 把一组内存效果交给通用算法。这里可以把契约写成下表。

| 动作 | 资源 | 关联对象 | 阶段 | 覆盖范围 |
|---|---|---|---:|---|
| Read | 默认内存资源 | 源操作数 | 0 | 全部源元素 |
| Write | 默认内存资源 | 目标操作数 | 1 | 全部目标元素 |

资源（resource）标识效果作用在哪一类状态上。某些方言还会为专用状态定义自己的资源。关联对象进一步指明这次读写与哪个操作数或结果等有关。`%src` 与 `%dst` 是不同 SSA 值，仍可能是同一存储上的两个视图。这里的资源也没有替你给出它们的字节区间。

阶段号描述**同一条操作内部**的先后。较小的阶段先执行，同阶段的编号没有额外规定先后。第一行的“全部”还说明源视图的每个元素都被读到。若换成一次 `load`，只读某个下标，就不能沿用全覆盖承诺。阶段 1 也不表示下一条指令必须等待一个周期。可以对照[官方对向量绝对值的建模](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)以及 [EffectInstance 的字段](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/SideEffectInterfaces.h)。

## 如何查询未知操作

```cpp
if (auto iface = dyn_cast<MemoryEffectOpInterface>(op)) {
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  for (auto &e : effects)
    if (isa<MemoryEffects::Write>(e.getEffect()))
      llvm::outs() << "write at stage " << e.getStage() << "\n";
}
```

这段代码只枚举接口直接报告的写。没有打印任何东西时，可能是只有读，可能是接口报告没有效果，也可能根本没有该接口。第九章的 `func.call` 就值得留意。工具知道这是调用、知道目标名字，也不等于它已经分析过外部函数的实现。

## 区域内部还会发生什么

[随书输入](../../../../../examples/mlir/scalar-compiler/inputs/effects.mlir)里有一个没有返回值的 `scf.if`。

```mlir
scf.if %c {
  memref.store %x, %mem[%i] : memref<4xi32>
}
```

若只盯着 `scf.if` 自己的显式操作数，甚至看不出 `%mem`。对于声明 `HasRecursiveMemoryEffects` 的操作，还需要走入嵌套区域。[isMemoryEffectFree 的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/SideEffectInterfaces.cpp#L316-L339)先看操作自身能否排除内存效果，再按声明递归查子操作。这里的 `store` 足以使查询失败。若既没有内存效果接口，也没有可用的递归声明，它同样不会报告无效果。

于是 `scf.if` 与外部 `func.call` 在[查询记录](../../../../../examples/mlir/scalar-compiler/results/effects.txt)中同为 `free=0`。前者能指出一处具体的条件写入，后者只说明缺乏保证。要进一步优化，前者可以尝试证明条件恒假，后者则需要查明调用目标的契约。
