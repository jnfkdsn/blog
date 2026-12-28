---
title: 从定义、写入和读取判定版本冲突
description: 用一条执行轨迹说明何时发生读写干扰，再把同一判断用于分支和循环。
keywords: 版本、读写冲突、RaW、定义可达性、别名、支配、重复区域、原地缓冲化
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Versions from './Versions.vue'
</script>

# 从定义、写入和读取判定版本冲突

下面的函数体返回两样东西，一张新表，以及更新前第一格里的旧数。

```mlir
%i = arith.constant 0 : index
%y = tensor.insert %v into %x[%i] : tensor<4xi32>
%old = tensor.extract %x[%i] : tensor<4xi32>
return %y, %old : tensor<4xi32>, i32
```

在 `%x[0]=2`、`%v=9` 时，标量必须返回 2。读数写在更新之后完全合法。因为两个操作都是从 `%x` 出发，读取者甚至没有使用 `%y`。

## 一条本来不存在的依赖

试着把 X 与 Y 放在同一块可写存储中。沿时间找出三个事件。

- **DEF** 给出了读取需要的定义。在这里是函数入口的 X。
- **WRITE** 如果选用这块存储，`insert` 会把第 0 格改为 9。
- **READ** 原来 `extract` 需要入口版本，现在却会读到 9。

<Versions />

选择“先读再写”时，标量 2 已经独立保存。选择“改读 Y”时，后来的读取本就应该得到 9。这两次试验分别改变了次序和需要的定义。第二次连源程序要求的结果也改了。

对这里的顺序程序，可按位置陈述正确性条件。对每次实际的读，沿这块存储向前找到该位置最后一次有效定义。它交付的内容必须符合源张量在该位置的值。能证明一直是原来那次定义，就有了充分理由。即使另一条写碰巧写回相同的数，要把这种巧合用作一般优化也需要额外证明。

## 路径决定三个事件能否相遇

考虑下列伪代码，两条分支中只有一条会执行。

```text
if flag:
    Y = update(X, 0, 9)
    use(Y)
else:
    use(X[0])
```

假设此后 X 再无用途，`use` 不保留引用。仅看这两条路径，写 Y 与读旧 X 不会出现在同一次选择里。若把 `use(X[0])` 移到合流点，真路径上就会出现写后读。不能拿假路径上的安全执行替真路径作证。

## 同一条读在下一轮会再次执行

```text
for i in 0, 1:
    emit(X[0])
    Y = update(X, 0, i + 7)
    use(Y)
```

X 在循环外给定，始终是那张初始表。每轮的读都排在本轮的写之前。若原地更新，第一轮写入的 7 仍会被第二轮读到，输出从 `2,2` 变成 `2,7`。

如果要表达“下一轮就要上次更新后的值”，则需要像[第 6 章](../representation/loop-carried-values.md)那样把结果传回。两个程序可以使用相同的下标，区别在每轮入口处绑定了哪个张量。

[One-Shot 的先后检查](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L268-L376)为此专门处理重复区域。支配关系能说明某次使用之前必经哪个定义点，仅看两行代码的先后却分不清两次进入之间发生了什么。
