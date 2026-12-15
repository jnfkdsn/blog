---
order: 10
title: 核心概念
updated: 2026-12-15
excludeFromSidebar: true
---

# 核心概念

第一次读 MLIR，可以从[同一段程序的几种表示](../../../../book/courses/mlir/representation/representations.md)开始。沿[课程目录](../../../../book/courses/mlir/index.md#读懂并构造一段-ir)能读到从语法树生成分支和循环。这里按需要查询的关系列出入口。

| 想看清的关系 | 入口 |
|---|---|
| 为什么一个函数里能同时出现循环和矩阵乘法 | [多层表示与方言](../../../../book/courses/mlir/representation/representations.md) |
| 怎么从一个操作数回到它的定义 | [从文本到对象](../../../../book/courses/mlir/representation/ir-model.md) |
| 怎样建立一个带源码位置的函数 | [从类型到第一次构造](../../../../book/courses/mlir/representation/building-ir.md) |
| 一个值在哪些块可用，沿不同路径应交出什么 | [SSA 与块参数](../../../../book/courses/mlir/representation/values-ssa.md)、[CF 与沿边传值](../dialects/cf.md) |
| 外层怎样取得分支内部的结果 | [区域怎样产生结果](../../../../book/courses/mlir/representation/region-results.md) |
| 值和静态描述怎样对应 | [类型、Attribute 与 Properties](./types_attributes.md) |
| 上一轮的结果怎么成为这一轮的输入 | [循环携带的值](../../../../book/courses/mlir/representation/loop-carried-values.md) |
| 同一条操作怎样连接值、区域、后继和符号 | [符号与隔离](../../../../book/courses/mlir/representation/symbols.md) |
| 怎样沿不同的路径建立并合并环境 | [从一棵语法树构造 IR](../../../../book/courses/mlir/representation/from-tree.md) |
| 一次读取何时能被另一次替代 | [内存、效果与优化边界](./effects.md) |

[按方言查操作](../dialects/index.md)　[查找编译器机制](../coverage.md)
