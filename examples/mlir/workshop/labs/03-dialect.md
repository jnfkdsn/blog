---
title: 实验 3　用方言表达受检加法与失败
description: 从调用发生在加法的哪一侧出发，设计能被 MLIR 验证的操作，检查未用的结果是否仍会影响执行。
outline: [2, 3]
---

# 实验 3　用方言表达受检加法与失败

把 `outside` 看作一个很简单的记录器。它把收到的整数记下来，再把同一个整数交还给调用者。比较两份函数的末行。

```text
return outside(x) + 1
return outside(x + 1)
```

只要加法能完成，两边都返回同一个整数，记录器却收到了不同的数。现在取 `x = 2147483647`。这个整数仍是合法的 `i32`，再加一就超出了范围。两次调用都得报告溢出。此时还有哪一次调用能留下记录？

[下载编译器构造与演进实验包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

从解压后的 `examples/mlir/workshop` 执行。第一组只需要 Python 3.10+。

```sh
python3 scalar.py --source --case before --at 0 2147483647
python3 scalar.py --source --case after  --at 0 2147483647
python3 scalar.py --tree --case after
```

[第一份程序](../checked/before.toy)得到 `overflow  calls=[2147483647]`。[第二份](../checked/after.toy)得到 `overflow  calls=[]`。第二棵树的外层仍有一次 `outside`，但它需要的实参没有算出来。

本实验要自己定义一项 MLIR 操作，让后面的编译器能从你交付的模块里恢复这条执行规则。完成到可以**生成、读回、验证和检验一次通用变换**。下一项才把它编成可调用的机器代码。

## 一次失败限制哪些后续计算

这门语言在数学整数上求两个操作数的和。结果属于 `[−2147483648, 2147483647]` 就继续，越过任一端就结束本次源程序调用，保留已有事件。表达式先求左边，再求右边。任何子表达式失败，包围它的计算也不能正常完成。失败所在的分支若没被选中，就没有这次失败。

只在函数末尾给最终整数补一次范围检查会漏掉什么？读一遍 [left.toy](../checked/left.toy)。

```text
return (outside(x) + 1) + outside(9)
```

对于最大输入，第一次加法还没产生可用的整数，右边的 `outside(9)` 就已经不该执行了。即便最后返回正确的错误码，调用者也无法撤销多记的 9。

在自己的模块上标出三个位置。给出负责产生整数的操作，找到作出“还能否继续”这一决定的地方，再指出它如何约束下一个事件。可以让一个操作直接表达带失败的加法，也可以把求值和控制转移分开。若某个结果只在成功时才有意义，说明失败路径上的使用者怎样被排除。普通的 `i32` 已经能表示所有合法结果，是否需要新类型由你决定。

## 从自己的操作定义读回模块

已有[实验 2](./02-rewriting.md)的个人工程，就保留自己的生成器和 Pass。若你下载的是早期的两项实验包，旧驱动收到新请求会报告 `unknown protocol`。对照新版 [main.py](../starter/main.py)，给现有驱动添上[第二版请求](../SCALAR.md)的分派与 `checked` 入口。再对照 [driver.cpp](../starter/driver.cpp) 的 `registerWorkshop`，在调用 `MlirOptMain` 前加入自己的注册。把改动合进个人工程即可，直接覆盖会丢失前两项实现。

第一次接手也可以从[构建说明](../README.md)开始。保留原来能读的标准方言。工具已经构建好、尚未加入自定义操作时，先试一对标准输入。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 scalar.py --opt "$opt" --roundtrip cases/cap.mlir
"$opt" checked/invalid.mlir
```

第一条读写命令会留下 `generic.mlir`、`printed.mlir` 和 `reread.mlir`。工具先打印通用格式，再从通用格式打印通常的写法，最后重新读入。操作没有专用打印器时，两种写法可以相同。第二条命令应报错。[函数](../checked/invalid.mlir)承诺返回 `i32`，实际却返回 `i1`。即使谁也没调用它，两处声明已相互矛盾。

轮到你的操作时，请自己构造一对输入。一个违反你定义的结构约束，给出**能归因到这项约束**的诊断。另一个结构合法，某次执行却会发生溢出。用同一工具重读两份输入。如果两份都因为不认识方言而失败，还没有检验到定义。不要开启允许未注册方言的选项。

<a id="让前端实际产生这项操作"></a>

### 从源语言加法生成受检加法操作

`scalar.py` 在[第一版绑定树](../README.md)上增加了有序的二元 `+` 和用户函数调用。先处理只有入口函数、没有辅助函数的程序。把自己工程里的 `checked` 接到生成器，接收 `stage=dialect` 的 v2 请求，在输出目录写出文本模块，返回 `{"artifact":"program.mlir"}`。命令可以替换成自己的可执行文件。

```sh
python3 scalar.py --stage dialect --case before --opt "$opt" -- python3 "$project/main.py"
python3 scalar.py --stage dialect --case after  --opt "$opt" -- python3 "$project/main.py"
```

检查器会使用你指定的工具重读模块。请从 `checkpoint.mlir` 追到 `reread.mlir`，说明是哪一处操作、属性、依赖或控制流保留了两份程序的区别。工具成功退出只能确认文件可以读写。还要找到设计中的操作确实出现、相关信息确实保留的证据。

## 当加法的结果没有使用者

[unused.toy](../checked/unused.toy) 中有一个从未读过的局部变量。

```text
var t: i32 = x + 1
return outside(6)
```

假如加法操作自己负责在溢出时终止调用，即使整数结果无人使用，删除它也可能让原本到不了的记录器开始工作。另一种设计把失败信息作为结果交给后续控制流。此时整数无人使用，失败信息却可能仍被分支读取。清理局部变量后，你的表示中还剩哪条依赖在约束 `outside(6)`？

选一种实际会查询你这项定义的机制，例如死代码删除，或一个决定运算能否提前的通用变换。保留开关这次处理的两份 IR，指出它询问的[接口或特性](https://jnfkdsn.github.io/blog/book/courses/mlir/dialect/traits.html)以及答案的依据。若设计中整数和失败分别由不同的结果表示，逐个查它们的使用者。仅仅看见加法还在，无法区分“必须保留”和“工具根本不了解这个操作”。

请交付操作定义、注册工具、能从树生成的两份模块、一次[验证器诊断](https://jnfkdsn.github.io/blog/book/courses/mlir/dialect/verification.html)和一次通用变换的观察。自己再选一个能揭穿过强接口承诺的程序，先写下正常和失败时应有的记录。把它留给[实验 4 的独立调用者](./04-calls.md)核对。

把 `before` 和 `after` 也留下。下一项先用这两个单函数程序接通 CPU 调用，再把同样的失败移到另一个函数里。
