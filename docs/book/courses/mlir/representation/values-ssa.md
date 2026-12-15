---
description: 让不同的边把原值和新值交给同一个出口。
title: SSA 与块参数
updated: 2026-12-15
pageClass: compact-tables mlir-intro
---

# SSA 与块参数

把上一章的加法放回条件里面。

```text
fn choose(c: bool, x: i32) -> i32 {
    if c { x = x + 1 }
    return x
}
```

从源程序看，最后一行要读 x。进入 MLIR 以后，原来的参数 `%x` 和加法的结果 `%inc` 已经是两个不同的值。假设要在两条路汇合以后写下 `func.return`（简写为 `return`），它只有一个输入位置。**这个位置该引用哪个定义？**

分别在两侧写返回很容易，真侧返回 `%inc`，假侧返回 `%x`。难的是让后面一整段计算只写一次。已经读过[传统编译里的支配与合流](../../traditional-compiler/control-flow/ssa.md)的读者，可以先想象那个 φ，再看 MLIR 把它拆到了什么地方。

## 一个公共出口

入口末尾的 `cf.cond_br` 读取 `i1` 条件，真时去第一个目标，假时去第二个。`cf.br` 则总是去它写明的目标。它们都是结束当前块的操作。`^left`、`^right` 和 `^join` 是块的标签。

<details>
<summary>试着让公共出口直接引用左侧的值</summary>

<!-- mlir-invalid: ssa-bad-dominance | does not dominate -->
```text
module {
  func.func @bad(
      %cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^left, ^right
  ^left:
    %one = arith.constant 1 : i32
    %only_left = arith.addi %x, %one : i32
    cf.br ^join
  ^right:
    cf.br ^join
  ^join:
    return %only_left : i32
  }
}
```

条件为假时，执行沿着 `入口 → ^right → ^join` 绕开了加法。用 `mlir-opt bad.mlir` 检查[这个程序](../../../../../examples/mlir/first/bad.mlir)，会在 `return` 处得到 `operand #0 does not dominate this use`。

</details>

从入口到使用处的每条路径都得先经过定义，这里的定义才**支配**使用。真侧的 `%inc` 不满足，假侧根本没做过加法。入口的 `%x` 倒是随时可用，可让出口一律返回它，真侧输入 10 也会得到 10。验证器能发现前一个错误，后一个错误要拿源程序来对照。

## 给汇合的块加一个参数

每个分支在离开时都知道该交哪个数。那就让它们各自把值带到出口，让出口只用一个名字接收。

![输入 10，左侧把加一的结果交给 join，右侧把原值交给 join。两条入边对应同一个块参数。](./images/ssa-join.svg)

把注意力放在两行 `cf.br` 的括号里，再看 `^join` 的括号。

<!-- mlir-example: ssa-merge -->
```text
module {
  func.func @choose_increment(
      %cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^left, ^right
  ^left:
    %one = arith.constant 1 : i32
    %inc = arith.addi %x, %one : i32
    cf.br ^join(%inc : i32)
  ^right:
    cf.br ^join(%x : i32)
  ^join(%selected: i32):
    return %selected : i32
  }
}
```

在 `cf.br ^join(%inc : i32)` 里，`%inc` 是这条边传去的**实参**。在 `^join(%selected: i32)` 里，`%selected` 是进入该块时得到的**块参数**。跳向一个带参数的块，有一点像带着实参调用函数。区别是这里没有“执行完再回到跳转处”这一步。

沿左边走，`%selected` 取这次加法的结果 11。沿右边走，`%selected` 取输入 10。入口里的 `%x` 在两种情况下都仍旧是 10。整个过程没有给任何一个 SSA 值重新赋值。

在[传统 SSA 的 φ 写法](../../traditional-compiler/control-flow/ssa.md#phi)里，走哪条路、取哪个值，集中写在汇合块开头。MLIR 把这份说明分布在目标块和指向它的各条边上。目标声明需要哪些参数，各条边逐项提供实参。这里恰好只有一项，如果有两项，就要按位置提供相应的两个值。`cf.br` 要求数量和类型逐项匹配，哪怕两个值都是整数，也不会自动把 `i32` 扩成 `i64`。

### 原值和新值一起用

把最后一行改成下面的两行。`@outside` 是一个接受并返回 `i32` 的外部函数，这里用它记录收到的数。

```text
^join(%selected: i32):
  %old = func.call @outside(%x)
    : (i32) -> i32
  return %selected : i32
```

第一次调用传入 `true, 10`。外部函数看到 10，`choose` 交回 11。第二次传入 `false, 10`，两个地方都得到 10。原输入支配出口，所以可以直接用。**需要通过块参数合在一起的，只有随路径改变的那一项。** 在[完整的 `@both`](../../../../../examples/mlir/first/choices.mlir) 中，即便外部调用的结果 `%old` 没有被使用，调用本身仍然会留下记录。

## 一条边可以直接带着实参走

有时，甚至不必为真侧、假侧各建一个块。来看另一个程序，它从两个有符号整数里选出较小的一个。

<!-- mlir-example: cf-same-target -->
```text
module {
  func.func @same_target(
      %a: i32, %b: i32) -> i32 {
    %less = arith.cmpi slt, %a, %b : i32
    cf.cond_br %less,
      ^join(%a : i32), ^join(%b : i32)
  ^join(%smaller: i32):
    return %smaller : i32
  }
}
```

`arith.cmpi` 的 `slt` 要求按有符号整数判断小于，结果是一个 `i1` 条件。输入 `-3, 10` 时选第一条边，传 `%a`。换成 `10, -3` 就选第二条边，传 `%b`。两次都返回 −3。如果写成无符号比较 `ult`，同一个表示 −3 的位串会被看成很大的正数，结果便不同。单凭 `i32` 看不出比较的解释方式。

这里两个目标标签完全相同，来源也都是入口块。仅仅记下“前一个块是入口”已经无法还原到底传来了哪个数。需要记下**走的是这条分支的哪一个后继位置**。这也是说“沿边传值”比说“从前一个块拿值”更准确的地方。

在[实际的分支对象](../../../../../examples/mlir/first/model.cpp)上，可以分别拿到后继块和对应的实参。下面的 `br` 是这个函数里的 `cf::CondBranchOp`。

```cpp
Operation *op = br.getOperation();
Block *yes = op->getSuccessor(0);
Block *no = op->getSuccessor(1);
Value a = br.getTrueDestOperands()[0];
Value b = br.getFalseDestOperands()[0];
```

| 后继位置 | 目标块 | 传给目标参数 0 的值 | 在分支全部输入中的位置 |
|---|---|---|---|
| 0，真 | `^join` | `%a` | 1 |
| 1，假 | `^join` | `%b` | 2 |

[实际读到](../../../../../examples/mlir/first/results/model.txt)的 `yes == no` 为真。分支有三个输入位置，第 0 个留给条件。后面两段实参各自从第 0 项数起，长度由这条分支记录。换一条分支，真侧的目标若需要两个参数，假侧的第一项就会跟着往后移。只根据目标块去查一份参数表，或者一律把输入 2 当成假侧第一项，都会出错。

而在原来的 `choose_increment` 中，`%inc` 必须先在左块里算出来。不能让入口的分支直接传一个还没有在那里定义的 `%inc`。

## 自己建出四个块

回到第一个函数。手里已有一个签名为 `(i1, i32) -> i32` 的函数 `fn`，函数体还是空的。[构造器](../../../../../examples/mlir/first/choose.cpp)先建好块和参数，稍后生成跳转就有明确的目标了。

```cpp
Block *entry = fn.addEntryBlock();
Value cond = entry->getArgument(0),
      x = entry->getArgument(1);
Block *left = fn.addBlock(),
      *right = fn.addBlock();
Block *join = fn.addBlock();
Value selected =
    join->addArgument(x.getType(), loc);
```

这里的 `selected` 已经是可以引用的 IR 对象。至于调用时它会得到多少，下面生成的两条边会规定。

```cpp
b.setInsertionPointToEnd(entry);
b.create<cf::CondBranchOp>(
    loc, cond, left, right);

b.setInsertionPointToEnd(left);
Value inc = addOne(b, loc, x);
b.create<cf::BranchOp>(
    loc, join, ValueRange{inc});

b.setInsertionPointToEnd(right);
b.create<cf::BranchOp>(
    loc, join, ValueRange{x});

b.setInsertionPointToEnd(join);
b.create<func::ReturnOp>(loc, selected);
```

`addOne` 在当前块写入常量和加法，沿用上一章的做法。`ValueRange{inc}` 是一个只装有 `inc` 的实参列表。每换一个块，就把插入点移过去。生成器会把两侧都写完，即使函数在一次调用中只会走一侧。

把 `ValueRange{inc}` 换成 `ValueRange{x}`，类型、参数个数和支配仍然正确。此时看假侧完全察觉不到错误，真侧的加法却白算了。这给了我们一条检查这类程序的办法，先查每个使用是否能拿到定义，再沿着每一条可能进入的边检查它拿到的是哪一个定义。

## 如果一侧已经返回

```text
if c { return x }
return outside(x)
```

这一次，条件为真时已经退出了函数。只有假侧还要生成 `outside(x)`。假设调用会写日志，即便它总是原样返回 x，也不能悄悄在真侧多调用一次。直接写成两个返回块即可，见[完整的提前返回与回边](../../../../notes/compile/mlir/dialects/cf.md)。下一章会把这个例子放进拥有区域的操作里，看看“走出分支”和“退出函数”有哪些不同。

<details>
<summary>支配规则适用于哪些区域</summary>

上面一直在 `func.func` 的函数体里。这里使用 SSA 控制流图区域（SSACFG Region），分支在同一个区域内连接各个块。入口不能再作为本区域的跳转目标，循环通常另设一个头块接收回边。隔着嵌套区域引用值时，还要检查能否从外层捕获它。

模块体使用另一类区域，即 Graph Region。在这个版本的 MLIR 中，图区域只能有一个块。同层操作之间不要求遵循普通控制流的先定义后使用顺序，具体操作还可以加限制。不能据此跨越函数边界取用另一个函数的局部值。读到陌生区域时，可以先查[区域的规则](https://mlir.llvm.org/docs/LangRef/#regions)，再判断哪种推理适用。

</details>

[下一章 · 区域怎样产生结果](./region-results.md)　[分支与后继实参](https://mlir.llvm.org/docs/Dialects/ControlFlowDialect/)　[支配分析的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Dominance.h)
