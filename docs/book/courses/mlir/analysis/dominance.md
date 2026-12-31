---
title: 支配关系与 SSA 值的可用位置
description: 从一个分支合流点读出 dominates 和 properlyDominates 的差别，再检查嵌套区域。
keywords: DominanceInfo、支配、严格支配、SSACFG、Graph Region、IsolatedFromAbove、支配性
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 支配关系与 SSA 值的可用位置

[第十九章](../dialect/region-edges.md)留下了一条本来可以消掉的比较。两条路径交回的整数都小于 100，比较却只能看见合流后的一个值。编译器需要一种办法，把各条路径上的知识带到这里。

先把“知识”换成“值”试试。如果两条路径交回的整数都小于 100，能不能选其中一个，代替合流后的值？即使两边碰巧算出了同一个数，也可能写出连验证都过不了的 IR。

这是接下来五章的分界。第 22 章查一条已有定义能在哪里使用、一次读取能否复用。第 23、24 章学习怎样在不能直接复用一个值的地方，合并关于它们的事实。第 25、26 章再看优化器怎样使用这些事实，最后回到那条比较。

## 从使用位置向前找反例路径

读[这个函数](../../../../../examples/mlir/scalar-compiler/analysis/inputs/availability.mlir)。取 `%x = 3`，走左路得 $4+3=7$，走右路得 $1+3=4$。

```mlir
func.func @choose(%c: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  cf.cond_br %c, ^left, ^right
^left:
  %a = arith.addi %x, %one : i32
  cf.br ^join(%a : i32)
^right:
  cf.br ^join(%one : i32)
^join(%v: i32):
  %s = arith.addi %v, %x : i32
  return %s : i32
}
```

`%a` 的定义在 `%s` 的前面，右路却从未执行它。在有入口的可达控制流图中，若从入口到块 $B$ 的每条路径都经过块 $A$，就称 $A$ **支配** $B$。入口支配合流块，左块不支配它。一条绕开左块的路径已经足以否定支配。

现在分开看两次使用。`cf.br` 用 `%a` 时，二者在同一块，定义已在前面执行。到了 `^join`，两条入边各自负责交出实参。`%v` 在合流块入口取得本次传来的值，它是这个块新定义的参数。无论走哪条路径，都可以在这里使用 `%v`。把 `%v` 改成 `%a` 会跨过这条界限。

如果把左边的加法换成另一个产生 1 的操作，两路数值相同，也只解决了替换的一半问题。仍须选择在两路都可用的定义，例如入口的 `%one`。

## 为什么一个结果会支配自己的生产者

从[实验中心](../../../../../examples/labs/index.md#mlir)下载整包。在 `examples/mlir/scalar-compiler/analysis` 按[手册](../../../../../examples/mlir/scalar-compiler/analysis/README.md)设置 LLVM/MLIR 20.1.8。本单元沿用 `course-opt`，另开构建目录。以下命令的最后一步还会改一次加法，先看标准错误的第一行。

```sh
python3 check.py --build --compare
opt=../runs/analysis/course-opt
"$opt" inputs/availability.mlir --course-availability
```

[探针](../../../../../examples/mlir/scalar-compiler/analysis/Queries.cpp)把函数交给 `DominanceInfo`。下面的 `sum` 是加法操作句柄，`sum.getResult()` 才是 `%s`。

```cpp
DominanceInfo dom(fn);
dom.dominates(sum.getResult(), sum);         // true
dom.properlyDominates(sum.getResult(), sum); // false
```

`dominates(Value, Operation *)` 的[第一项判断](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Dominance.h#L158-L171)就是“这个值由当前操作定义吗”。相等也算支配。这个答案不能拿来证明可以把 `%s` 接到自己的输入上。在这种有 SSA 次序的区域里，要查新操作数在使用前是否已经可用，应当看**严格支配**。

对于块参数，[严格支配查询](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Dominance.cpp#L339-L350)却用普通的块支配。`%v` 和加法同在 `^join`，块入口已经在第一条操作之前。若要求参数所在的块严格支配自己，反而会错误拒绝这个加法。

## 跨区域还要查哪两层约定

设 `%s` 改成 `scf.if` 的结果。外面的 `%x` 可以供分支内部使用，反过来把 `%s` 接回自己的分支体就有问题了。分支体必须先交出结果，`%s` 才能取得值。[值支配的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Dominance.cpp#L339-L350)专门排除了定义操作包着使用位置的情况。

还要看区域的种类和捕获规则。上面的块内先后顺序适用于 SSACFG。在 [Graph 区域](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Dominance.h#L139-L153)中，同一块里的操作在这套查询里彼此支配，不能据此读出运行先后。对于第十八章的 [`my.scope`](../dialect/scope.md)，即使外面的值已经可用，隔离约定仍然会禁止直接捕获，要通过入口参数传入。

支配沿着从入口到使用处的路径回答“之前是否已有这个定义”。接下来把视线转向另一边。程序走过左块的加法后，还需要保存 `%x` 吗？
