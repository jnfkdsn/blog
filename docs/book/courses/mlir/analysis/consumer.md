---
title: 从比较替换到分支消除
description: 跟踪真值常量的使用，辨认操作数方向、符号解释、后续清理和不可删除的调用。
keywords: 比较谓词、slt、sgt、ult、IRRewriter、分支消除、外部效果
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 从比较替换到分支消除

把 `%v` 的有符号范围限制在 $[-4,99]$。下面三条比较放在同一个位置都合法。前两条在数学上等价。此时随书 Pass 只会改第一条。

```mlir
%a = arith.cmpi slt, %v, %k : i32
%b = arith.cmpi sgt, %k, %v : i32
%c = arith.cmpi ult, %v, %k : i32
```

这里 `%k` 是常量 100。看 [`consumers.mlir`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/consumers.mlir) 中的 `@edit`、`@swapped` 和 `@unsigned`。它们分别用这三种方式构造函数返回的那一位。

## 有结论，还要有会使用它的规则

在 [`collect`](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp) 里，工具先筛选左侧为普通标量 `i32` 的观察点。上界模式下，只有同时满足以下条件的比较才进入待改列表。

```cpp
if (!multiples && cmp && cmp.getPredicate() == arith::CmpIPredicate::slt) {
  auto k = cmp.getRhs().getDefiningOp<arith::ConstantIntOp>();
  prove = k && k.value() == 100 && f.kind == Fact::Yes;
}
```

这里的 `f` 来自左侧值的格。`@swapped` 的[读数](../../../../../examples/mlir/scalar-compiler/analysis/results/edit.txt)是 `lhs=any rhs=below`。范围信息并没有丢，消费规则没有处理另一种方向。可以增加等价分支，也可以先把比较统一到适合匹配的形式。

`@unsigned` 却显示 `lhs=below rhs=any`，与第一条相同。现在取 `%v = -1`，按无符号解释它是 $2^{32}-1$。有符号小于为真，无符号小于为假。去掉规则里对谓词的限制就会错。类型 `i32` 没变，对位串的解释由比较谓词决定。

## 变换负责交出一位真值

`Solve` 在求解结束后执行下面的替换。

```cpp
rw.setInsertionPoint(cmp);
rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 1, 1);
```

两个 1 分别指定常量的值和位宽。标量比较的结果是 `i1`。在原位置建立同类型结果，原来使用它的 `extui` 或 `cf.cond_br` 都能接收这个新值。如果比较是向量比较，结果形状就不同了，这也是不能略过输入筛选的原因。

在 `@branch` 里，成功分支返回限幅的结果，失败分支返回 −999。对照同一程序的三个位置。

| 观察位置 | 条件 | 成功返回的值 |
| --- | --- | --- |
| [输入](../../../../../examples/mlir/scalar-compiler/analysis/inputs/consumers.mlir) | `cmpi slt` | `%v` |
| [只替换比较](../../../../../examples/mlir/scalar-compiler/analysis/results/replaced.mlir) | `cf.cond_br %true` | `%v` |
| [再规范化](../../../../../examples/mlir/scalar-compiler/analysis/results/clean.mlir) | 不再分支，直接返回 | `%v` |

规范化消除了不再可能选中的分支。限幅却还在，因为成功分支需要返回的就是它的结果。`@edit` 的返回值只依赖比较，最后可以直接返回 1。区分两个用途以后，便能预测相同的局部替换为什么会留下完全不同的函数体。

还有一个可接着做的小实验。在清理记录里找到 `@swapped`。这个版本的规范化把它写成了 `slt %v, %k`。重新运行一次分析，观察 `swapped` 和 `unsigned` 各自的日志。

```sh
../runs/analysis/course-opt results/clean.mlir --course-solve --course-replace
```

## 原程序已经收敛，为什么再求一次还能多删一条

把刚才的第一条比较拿去控制[第 24 章的分支](./edges.md)。这次真侧交出 7，假侧交出 120。合流之后再做一次小于 100 的比较。顺着具体执行看，第一次比较恒真，于是必选 7，第二次也恒真。

```mlir
%v = my.clamp %x bounds(-4, 99) : i32
%c = arith.cmpi slt, %v, %k : i32
cf.cond_br %c, ^yes, ^no
^yes:
  cf.br ^end(%lo : i32)
^no:
  cf.br ^end(%hi : i32)
^end(%t: i32):
  %ok = arith.cmpi slt, %t, %k : i32
```

[实验](../../../../../examples/mlir/scalar-compiler/analysis/inputs/feedback.mlir)还准备了一份直接跳到同一合流块的版本。在第一次求解中，`Forward` 给 `%v` 写了 `below`，却没有把 `%c` 为真这个结论写进常量分析使用的格。直到工作队列排空，控制流分析仍要保留两个来源。等 `collect` 算出第一条比较可以替换，第二条拿到的已经是合入 120 之后的状态了。

```sh
opt=../runs/analysis/course-opt
"$opt" inputs/feedback.mlir --course-solve --course-replace --course-solve
"$opt" inputs/feedback.mlir --course-solve --course-replace --canonicalize
```

第一条命令有两次 `--course-solve`。`--course-replace` 是进程选项，两次都允许改写。第二条命令则从原输入重新开始，第一轮之后直接规范化。

| 送到 `^end` 的方式 | 第一次替换后 | [第二次求解并替换后](../../../../../examples/mlir/scalar-compiler/analysis/results/feedback.mlir) | [第一轮后直接规范化](../../../../../examples/mlir/scalar-compiler/analysis/results/feedback-clean.mlir) |
| --- | --- | --- | --- |
| 经过两个中间块 | 只剩第二条比较 | 比较都已替换 | 直接返回 1 |
| 两次都直接跳到 `^end` | 只剩第二条比较 | 仍有第二条比较 | 直接返回 1 |

[第二轮](../../../../../examples/mlir/scalar-compiler/analysis/results/feedback.txt)面对的是已经写入常量 `true` 的新程序。对经过两个中间块的版本，这次能排除假侧。对目标相同的两个位置，两组实参仍共用同一对块构成的键，精度损失还在。规范化可以直接折叠已知条件的分支，连保留这处分支的必要都没有了。

这里有两种停止条件。对固定 IR，已有抽象约束再传播也不会变化。把证明写进 IR 之后，新产生的常量还能影响下一次变换。理解这两件事的区别，才能判断什么时候重跑有用，什么时候要去改信息的表示。

## 常量返回也可能需要外部调用

[`@event`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/calls.mlir)先调用 `outside(x)`，再把调用结果限制到 $[-4,99]$。对任何正常返回的整数都能证明比较为真。这个证明没有对 `outside` 何时返回、返回之前做了什么作出承诺。[改写后的程序](../../../../../examples/mlir/scalar-compiler/analysis/results/calls.mlir)仍然先调用它。

对照 `@external`，它直接比较外部函数的返回值，缺少限幅。令测试宿主记录实参并原样返回。[传入 100](../../../../../examples/mlir/scalar-compiler/analysis/results/execution.txt) 时，前者得到 `(1, [100])`，后者得到 `(0, [100])`。这个输入同时检查了两个错误，一个是把未知返回值当成一定小于 100 的整数，另一个是算出常量后把调用也删掉。只查比较还剩几条，分辨不出第二个错误。
