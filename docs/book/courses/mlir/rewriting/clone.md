---
title: 用 IRMapping 克隆带捕获的区域
description: 一次通过验证的克隆为何在 81 对输入中算错 36 对，沿条件和区域内的值分别追查。
keywords: IRMapping、clone、外部捕获、modifyOpInPlace、深拷贝
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

<script setup>
import CloneTrace from './CloneTrace.vue'
</script>

# 用 IRMapping 克隆带捕获的区域

现在给 `distance(x,y)` 增加第二段计算，返回 $|x|-|y|$。取绝对值的程序已经写过一次。能否把 `x` 映射成 `y`，对 `scf.if` 做一次深拷贝，再用原结果减去新结果？

```sh
runs/build/objects forgot inputs/distance.mlir
```

这个版本可以通过验证。试算 `x = −3, y = 4`。第一段取到 3，第二段取到 −4，最后得 7。

## 区域的外面还有一条依赖

`scf.if` 的条件是一个 `i1` 值。比较操作在前面独立定义了它。复制整个 `if` 会复制区域里的减法和两处 `yield`，不会沿着输入递归复制所有定义。条件本身恰好是一个需要处理的外部引用。

<CloneTrace />

在漏掉比较的版本里，减法已经正确地计算 `0−y`。控制它的却仍是 `x<0`。这就解释了两类容易漏掉的测试。两数同号时，旧条件碰巧选对分支。`y=0` 时，两侧都返回零。要区分两个程序，可以让 `y` 严格为正而 `x` 为负，或者让 `y` 为负而 `x` 非负。

## 映射表如何随克隆增长

[完整实现](../../../../../examples/mlir/scalar-compiler/src/objects.cpp)按定义顺序处理依赖。下面的 `choice` 是原选择，`cmp` 是原比较。插入点在原 `return` 之前。

```cpp
rw.setInsertionPoint(ret);
IRMapping map;
map.map(fn.getArgument(0), fn.getArgument(1));
rw.clone(*cmp, map);
Operation *copy = rw.clone(*choice, map);
Value diff = rw.create<arith::SubIOp>(ret->getLoc(), choice.getResult(0),
                                     copy->getResult(0));
rw.modifyOpInPlace(ret, [&] { ret->setOperand(0, diff); });
```

| 时刻 | 需要查到的对应关系 | 没有另建映射的值 |
|---|---|---|
| 克隆比较之前 | 原 `x` 对应 `y` | 零常量沿用原值 |
| 克隆比较之后 | 原条件对应新条件 | 零常量仍共享 |
| 克隆真分支时 | 原取负结果对应新取负结果，供新 `yield` 查找 | 仍能看见同一个零 |
| 克隆选择之后 | 原选择结果对应新选择结果 | 外层减法同时要用新旧结果 |

`clone` 遇到已映射的外部值时使用对应值，未映射的外部值仍沿用原值。因此“遗漏条件”和“有意共享零”走的是同一种回退路径。单靠映射表无法知道作者的意图。若反过来先复制选择，再把比较复制到表里，已有的选择也不会自动重接。这张表只在执行克隆时被查阅。参见 [IRMapping](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/IRMapping.h) 和 [Operation 的克隆实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Operation.cpp)。

## 从失败输入推回遗漏的引用

在 −4 到 4 之间，`x` 有 4 个负值、5 个非负值。第一类错误有 $4\times4$ 对，第二类有 $5\times4$ 对，共 36 对。[CPU 对照](../../../../../examples/mlir/scalar-compiler/results/objects.txt)恰好得到这个数。运行 `objects clone` 版本后，81 对全部符合预期。

两份 IR 中每一个条件都由一个可见的 `i1` 定义。要发现它来自错误的比较，需要检查数据的**来源**，或者构造使新旧条件给出不同答案的输入。第九章检查两个操作数是否来自同一个形参，这里可以进一步查第二次比较的左操作数和第二个 `if` 的条件。
