---
title: C++、DRR 与 PDLL 的匹配结果和错误定位
description: 让一条语法正确的规则删错操作数，在实际返回值上找到反例。
keywords: 模式诊断、匹配失败、反例、等价性检验、GreedyRewriteConfig、原生约束
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# C++、DRR 与 PDLL 的匹配结果和错误定位

<span id="三种改写的对照与匹配错误定位"></span>

把三种实现放进同一个驱动，先确保每次只有被比较的那一种进入模式集。实验还把 `GreedyRewriteConfig::fold` 设为假，避免折叠抢先消掉目标。贪心驱动仍能清理无用操作，因此保留本章开头的多结果返回。

```sh
opt=../runs/dialect/course-opt
"$opt" inputs/patterns.mlir --my-patterns=kind=cpp
"$opt" inputs/patterns.mlir --my-patterns=kind=drr
"$opt" inputs/patterns.mlir --my-patterns=kind=pdl --my-pdl-file=results/rule.mlir
```

[三次打印相同的结果](../../../../../examples/mlir/scalar-compiler/dialect/results/matched.mlir)中，两个右加零都消失，`x + 1`、`0 + x` 和 `x + n` 都保留了。还要看 `return` 的五个位置。只数加法个数，完全可能漏掉“删对了两条却交错了结果”这种错误。

## 从返回位置追到定义

更隐蔽的错误甚至能保留整行 `return`。给这三条加法各起个名字。试着只交换 `%p` 和 `%l` 等号**右边**的表达式。

```mlir
%p = my.add %x, %one : i32
%l = my.add %zero, %x : i32
%s = my.add %x, %n : i32
return %x, %p, %x, %l, %s : i32, i32, i32, i32, i32
```

三种加法仍各出现一次，返回行的字面拼写一个字符都没变，类型和支配关系也合法。但传入 `(3, 5)`，调用者收到的是 `(3, 3, 3, 4, 8)`，原来应该收到 `(3, 4, 3, 3, 8)`。如果三种改写都犯同一种错，彼此对照也发现不了。

沿用[第九章的 FileCheck 捕获](../rewriting/regression.md)，把名字绑定在**有特定操作数的定义**上，再去检查使用。下面摘出[完整检查](../../../../../examples/mlir/scalar-compiler/dialect/inputs/patterns.mlir)的几行。`X` 来自第一个形参，`ZERO`、`ONE` 分别来自两个常量。

```text
// CHECK-DAG: [[PLUS:%[a-zA-Z0-9_]+]] = my.add [[X]], [[ONE]] : i32
// CHECK-DAG: [[LEFT:%[a-zA-Z0-9_]+]] = my.add [[ZERO]], [[X]] : i32
// CHECK-DAG: [[SUM:%[a-zA-Z0-9_]+]] = my.add [[X]], [[N]] : i32
// CHECK: return [[X]], [[PLUS]], [[X]], [[LEFT]], [[SUM]] : i32, i32, i32, i32, i32
```

`CHECK-DAG` 允许三条独立定义交换排列顺序。错误版本里，`PLUS` 会跟着 `x + 1` 绑定到 `%l`，第二个返回位置却仍引用 `%p`。最后一行就能发现错误。对于[需要重新匹配的例子](../../../../../examples/mlir/scalar-compiler/dialect/inputs/revisit.mlir)，同样要检查剩下的加法确实计算 `0 + n`。把它误接成 `x + n`，仍只剩一条加法，可第三项会从 5 变成 8。

[实验程序](../../../../../examples/mlir/scalar-compiler/dialect/check.py)让每种实现分别接受这些检查，还把改写后的两个函数展开到 CPU 上执行。为沿用标量调用入口，每个返回位置各有一段包装代码，调用原函数后只取这一项。这里两段程序都确定、无副作用且总能返回，才可以重复调用后拼成[一组结果](../../../../../examples/mlir/scalar-compiler/dialect/results/pattern-values.txt)。若每次调用都会推进一个计数器，这样拼出来的元组甚至可能从未在任何一次调用中出现过。

## 拒绝一条规则，还是拒绝一次匹配

把 DRR 约束写成 `IsZero $missing`，再把 PDLL 相应位置改为 `IsZero(missing)`。[两个生成工具的诊断](../../../../../examples/mlir/scalar-compiler/dialect/results/pattern-error.txt)分别指向未绑定和未定义的名字。坏的是规则，根本不必提供被优化程序就可以发现。

若规则正确，拿一条 `x + 1` 来试却匹配失败，反而是应有的行为。C++ 里可以沿着 `failure()` 回看判断。生成的 DRR 代码有对应的 `notifyMatchFailure`。在解释器方言里，可以沿原生条件的失败边找到本次尝试结束的位置。一次合法的不匹配不应让整个编译失败。

## 零值约束绑定到错误的操作数会怎样 {#把名字改成另一个已经绑定的名字}

现在只把 PDLL 的 `IsZero(z)` 改为 `IsZero(x)`，仍然用 `x` 替换整条加法。两个名字都是合法的 `Value`，模式可以编译。让它看[一个只有一条加法的函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/side.mlir)。

```mlir
%z = arith.constant 0 : i32
%left = my.add %z, %x : i32
return %left : i32
```

不要把规则里的 `x` 和函数形参 `%x` 按拼写配对。模式的第一个位置在这个候选上绑定的是 `%z`，第二个位置才是 `%x`。正确规则无法证明右边为零，[保留加法](../../../../../examples/mlir/scalar-compiler/dialect/results/right.mlir)。错误规则看见左边是零，直接[返回左边](../../../../../examples/mlir/scalar-compiler/dialect/results/wrong-side.mlir)。给函数传 7，[实际返回](../../../../../examples/mlir/scalar-compiler/dialect/results/side.txt)就从 7 变成了 0。

这和第十九章错误的范围模型恰好能对照。那里是消费者的推理正确，依据却不可靠。这里判断一个值是否为零的函数一直正确，调用方却把错误的位置交给它。诊断一个可疑的优化时，可以先把“查询给出了什么答案”和“程序拿哪个对象去问”分别写出来。

从本专题开头回看，一条新操作要能被准确构造和识别，要说明自己的值、区域与执行条件，还要以别的程序能调用的方式交出其中一部分知识。最后这些知识还会变成一次真实替换。下一步再遇到不能回答的比较，就要分清，究竟是操作缺少一项承诺，还是证明所需的事实来自别处，尚未到达这里。
