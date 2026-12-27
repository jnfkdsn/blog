---
title: 存储键、哈希与上下文内的类型唯一化
description: 从两次 RangeType 构造追到同一份存储，区分键相等和范围包含。
keywords: StorageUniquer、TypeStorage、KeyTy、hashKey、MLIRContext、唯一化
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 存储键、哈希与上下文内的类型唯一化

两个独立解析出来的 `!my.range<-4, 7>` 出现在同一个函数里。检查返回类型时，是否每一次都得重新比较两个整数？若类型改成“由一百个字段组成的结构”，每一处类型判断是否也要遍历一百次？

MLIR 把一部分工作移到了取得类型的时候。在同一个 `MLIRContext` 中，同一种类型定义、同一个参数键对应同一份存储。以后比较两个类型句柄，只要比较它们指向的存储。这称为唯一化（uniquing）。

## 先规定什么算同一个键

在 `MyTypes.cpp.inc` 里找到 `RangeTypeStorage`。它的 `KeyTy` 是 `std::tuple<int64_t, int64_t>`。下面按用处摘出生成代码的三个决定。

| 决定 | 对 `range` 的实现 |
|---|---|
| 如何得到候选位置 | `hash_combine(lower, upper)` |
| 找到候选后怎样确认 | 下界相等，而且上界相等 |
| 没找到时保存什么 | 分配一个存储对象，保存上下界 |

第一次取 `RangeType::get(ctx, -4, 7)`，若表中没有这项，就要创建它。第二次的两个整数即使来自另一段文本，也会在同一个键上命中。`BoundsAttr` 恰好也带这两个参数，但它们属于另一种定义，不能跨种类合并。另一个上下文也有自己的表。把句柄当成跨上下文、跨进程的永久编号没有意义。

## 哈希和相等各自允许什么

设相等关系为 $\sim$，哈希函数为 $H$。查找能成立，至少需要

$$
k_1\sim k_2 \Longrightarrow H(k_1)=H(k_2).
$$

若两个不同的区间碰巧有相同哈希，还可以用相等比较区分。反过来，如果相等的键可能被分到不同位置，查找可能根本遇不到原来的对象。表中会出现两份本应共用的存储，后面的句柄比较就失去了依据。

还有一个更早的条件，$\sim$ 必须真的是等价关系。把“这两个区间有重叠”当成相等会怎样？$[0,1]$ 与 $[1,2]$ 有重叠，$[1,2]$ 与 $[2,3]$ 也有，首尾却没有。先插入中间的区间还是两端的区间，可能改变合并结果。范围包含同样不能直接当成身份相等，它甚至不是对称关系。

[StorageUniquer](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Support/StorageUniquer.h)负责按键查找和分配，[Type](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Types.h)保留轻量的句柄。它们依赖一件到目前为止很容易满足的事，已经存进去的键必须稳定。两个整数按值拷贝就够了。下一节把两个整数换成一个长度未知的数组。
