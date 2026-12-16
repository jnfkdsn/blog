---
area: 语言与编译
order: 20
description: 从一次表达式求值出发，理解作用域、闭包、副作用和可变存储。
---

# 编程语言与程序语义

读程序时，我们常能直接说出最后的结果。如果要让编译器把两个表达式交换次序，往往还要查清每次读取在什么时候发生，失败之前又已经做过哪些事。

<span id="从一次求值开始"></span>

<!-- chapters -->

## 表达式、函数与操作语义

- [导读　程序语义与求值](./evaluation.md)　从一个表达式的求值判断出发，追踪作用域、闭包和可变存储。

<!-- /chapters -->

这篇导读串起了后续多章要分别推导的概念。希望先看编译器如何处理名字，可以接着读[从名字绑定到带类型的语法树](../traditional-compiler/frontend/names-and-types.md)。希望先研究重排会改变什么，可以回到[编译器究竟能改变什么](../compilation-principles/contract.md)。

[从求值到程序等价的九章安排](../../compiler/curriculum.md#course-programming-languages)
