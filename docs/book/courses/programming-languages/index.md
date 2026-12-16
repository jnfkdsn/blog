---
area: 语言与编译
order: 20
description: 从求值规则推导程序行为，比较小步与大步、代换与闭包，研究状态、类型与等价。
---

# 编程语言与程序语义

读程序时，我们常能直接说出最后的结果。如果要让编译器把两个表达式交换次序，往往还要查清每次读取在什么时候发生，失败之前又已经做过哪些事。

[导读](./evaluation.md)用一段小程序把名字、状态、效果和类型放在一起。想系统学习，可以直接从[一棵求值推导树](./operational/judgments.md)开始。前两章只假定你熟悉函数和条件式，不要求先写过编译器。

第 1 章先在没有变量的语言里说明“算出一个值”究竟是什么意思，再证明一步一步走和直接求结果为何能对上。第 2 章让程序本身也成为值。解释器可以把实参写进函数体，也可以把它留在环境里。两种做法可以在同一组程序上比较。下载[实验目录](https://github.com/jnfkdsn/blog/tree/main/examples/programming-languages/semantics)中的文件，按[运行说明](../../../../examples/programming-languages/semantics/README.md)用 Python 复现。

<span id="从一次求值开始"></span>

<!-- chapters -->

## 表达式、函数与操作语义

- [导读　程序语义与求值](./evaluation.md)　从一个表达式的求值判断出发，追踪作用域、闭包和可变存储。

<!-- chapter 1 表达式求值与大步、小步语义 -->

- [第 1 章 · 1　大步语义与求值推导树](./operational/judgments.md)　从一条没有被执行的分支出发，给常量、加法和条件式写求值规则，辨认一份推导到底证明了什么。
- [第 1 章 · 2　小步语义与求值上下文](./operational/steps.md)　把下一步拆成选位置和做运算。由上下文的形状推出求值顺序和确定性。
- [第 1 章 · 3　值、错误、卡住与发散](./operational/outcomes.md)　四段程序里只有一段得到值。逐步观察错误如何传播，判断什么时候可以断言程序不会结束。
- [第 1 章 · 4　大步与小步为什么得到同一个值](./operational/agreement.md)　从一棵求值推导构造完整步序列，再用一步反推引理证明反方向。

<!-- chapter 2 名字绑定、环境与闭包 -->

- [第 2 章 · 1　名字绑定、自由变量与避免捕获的代换](./functions/binding.md)　同样是把 x 换成 y，为什么一个新出现的同名形参会改变结果？沿绑定关系推导改名条件。
- [第 2 章 · 2　函数应用与按值调用](./functions/application.md)　把函数当成值，定义调用时发生的那一步。让一个用不到的实参改变整个程序的行为。
- [第 2 章 · 3　词法作用域、环境与闭包](./functions/closures.md)　一个函数里同时出现了两个 x。跟随定义、调用和返回，查清实参和函数体分别在哪里取值。
- [第 2 章 · 4　代换与环境的对应关系](./functions/readback.md)　把闭包还原成可以独立求值的函数，证明两种解释对同一个纯程序给出相应的值。
- [第 2 章 · 5　递归绑定与无限归约](./functions/recursion.md)　一次递归调用怎样找到函数自己？将递归名字延迟到调用时绑定，再比较有限推导和无限展开。

<!-- /chapters -->

希望先看编译器如何处理名字，可以接着读[从名字绑定到带类型的语法树](../traditional-compiler/frontend/names-and-types.md)。希望先研究重排会改变什么，可以回到[编译器究竟能改变什么](../compilation-principles/contract.md)。

[从求值到程序等价的九章安排](../../compiler/curriculum.md#course-programming-languages)
