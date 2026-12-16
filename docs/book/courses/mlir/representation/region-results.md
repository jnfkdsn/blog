---
description: 把两侧装进一次选择，再追踪展开后的结果和调用。
keywords: Region、区域结果、InsertionGuard、convert-scf-to-cf
title: scf.if 怎样从选中的区域取得结果
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

<script setup>
import ChoiceTrace from './ChoiceTrace.vue'
</script>

# scf.if 怎样从选中的区域取得结果

<span id="区域怎样产生结果"></span>

把[上一章](./values-ssa.md)的函数交给一个想改写条件语句的编译器。它可以从 `cf.cond_br` 找到两条出边。再往后，哪几个块属于真侧，哪几个属于假侧，走到哪里算是结束了这次选择？有时两侧会在同一处汇合，有时一侧会直接退出函数。仅看这条跳转还不知道答案。

如果前端刚刚读完一条有明确边界的 `if`，它手里恰好有这份信息。可以让一个操作把两段程序保存在自己内部，并把整次选择得到的值交给后面的计算。这就是结构化控制流方言（Structured Control Flow，SCF）中 `scf.if` 的做法。

## 让 scf.yield 交出所选分支的值 {#让整个选择提供一个值}

仍然是条件为真时加一，为假时保留原值。先把显式跳转中负责传值的三处摘出来。

```text
真侧    cf.br ^join(%inc : i32)
假侧    cf.br ^join(%x : i32)
汇合    ^join(%selected: i32)
```

现在把左块和右块各自装进一个区域。跳转的目的地原来就知道要接收一个 `i32`，于是可以把这个要求写到外层 `scf.if` 上。

<!-- mlir-example: if-result -->
```text
module {
  func.func @choose_scf(
      %cond: i1, %x: i32) -> i32 {
    %selected = scf.if %cond -> (i32) {
      %one = arith.constant 1 : i32
      %inc = arith.addi %x, %one : i32
      scf.yield %inc : i32
    } else {
      scf.yield %x : i32
    }
    return %selected : i32
  }
}
```

如果只读最外面这个块，它现在只有两条操作，`scf.if` 和 `func.return`。加法已经进了 `scf.if` 的第一个区域。`scf.if` 拥有两个区域，条件为真时进入 then，条件为假时进入 else。这里每个区域都恰好有一个块。

沿着真侧走，`scf.yield %inc` 结束当前区域，把加法结果交给外层的 `scf.if`。它不写跳转标签。谁接收这个值、接下来到哪里执行，由拥有区域的操作规定。此处得到一个 `i32` 结果，继续执行 `scf.if` 后面的返回。走假侧则直接交出 `%x`。

**原来 `%selected` 是汇合块的参数，现在它是 `scf.if` 的结果。** 在两份 IR 中，`return` 都只需引用一个值。变化的是这个值在哪里定义，以及哪条规则把它同两侧的计算联系起来。

下面用相同输入分别调用两个函数。先切换真假，再试着只改变 SCF 的假侧。路径说明按 IR 推演，返回值取自[本机执行记录](../../../../../examples/mlir/ir-construction/results/paths.json)。

<ChoiceTrace />

修改后的 [`@adjust`](../../../../../examples/mlir/ir-construction/inputs/choices.mlir) 把常量 1 放到选择之前，假侧改成下面两行。

```text
%dec = arith.subi %x, %one : i32
scf.yield %dec : i32
```

在输入 10 上，原来两种表示都得到真侧 11、假侧 10。只有改了计算以后，假侧才得到 9。若只测条件为真，连这个明确改变了程序含义的版本也会通过。

## 区域能捕获外面的值，里面的值能直接拿出去吗 {#为什么能从外面拿-x-却不能把-inc-直接拿出去}

看一看 `scf.if` 的操作数列表，那里只写了 `%cond`。加法却可以直接引用外面的 `%x`。这种直接使用外层值的做法叫**捕获**。`scf.if` 的分支块没有参数，它允许使用在选择处就已经可用的外层值。`@adjust` 中两个分支都能引用提前准备好的 `%one`，原因相同。

反方向则不同。`%inc` 在 then 内定义，它的作用域没有延伸到函数体外层的 `return`。即使我们知道某次调用的条件一定为真，这条结构限制也还在。要让外面使用那次加法的结果，需要安排一个外面看得见的定义。这里由两个 `yield` 分别供值，`scf.if` 定义 `%selected`。

可以用一个小变动区分作用域和运行次数。把常量留在 then 中，再让 else 的减法引用它。此时两个区域互为同级，else 看不到 then 里的定义。把常量放在 `scf.if` 前就解决了这个问题。如果准备这个值需要调用另一个函数，能否这样挪，就还得考虑原来没走那一侧的时候会发生什么。

外层能否被捕获也有边界。`func.func` 具有 `IsolatedFromAbove` 约束，不能像这里的 `scf.if` 一样直接读取定义在函数外面的 SSA 值。给函数传值通常要经由参数。至于 `@outside` 这样的符号名，遵循[另一套查找规则](./symbols.md)。

## 写完分支后，怎样恢复插入点 {#从内部写完-回到哪里}

用构造器来写一次。函数入口里已经有 `cond` 和 `x`，插入点也在入口块末尾。

```cpp
auto pick = b.create<scf::IfOp>(
    loc, TypeRange{x.getType()},
    cond, true);
{
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(
      pick.thenBlock());
  Value inc = addOne(b, loc, x);
  b.create<scf::YieldOp>(loc, inc);
  b.setInsertionPointToStart(
      pick.elseBlock());
  b.create<scf::YieldOp>(loc, x);
}
b.create<func::ReturnOp>(
    loc, pick.getResult(0));
```

`TypeRange{x.getType()}` 声明这次选择交回一个与 x 同类型的值。最后的 C++ 参数 `true` 表示要创建 else 块。**程序运行时选哪一边由 `cond` 决定。** 构造器现在必须把两边都写出来。

`InsertionGuard` 保存的是刚建完 `scf.if` 时外层的插入点。花括号里的代码先后进入两块，补齐各自的 `yield`。离开 C++ 作用域时，守卫恢复插入点，最后一条返回就写到了 `scf.if` 后面。[完整构造器](../../../../../examples/mlir/ir-construction/src/choose.cpp)中的 `buildCF` 与 `buildSCF` 接收同样的函数签名。

如果把分支里的 `scf.yield` 直接换成 `func.return`，就把两种退出混淆了。后者要求所属区域的父操作是 `func.func`，这里直接的父操作却是 `scf.if`。验证器会[拒绝这份改动](../../../../../examples/mlir/ir-construction/results/diagnostics.txt)。嵌套两层选择时也一样，内层 `yield` 先交给内层选择，外层还可以继续做别的计算。

## 一侧提前返回，剩下的语句放在哪里

```text
if c { return x }
return outside(x)
```

这段程序条件为真时已经结束，只有假侧应该调用外部函数。[显式跳转版本](../../../../notes/compile/mlir/dialects/cf.md#early-return)可以让两个块分别返回。若用 `scf.if`，可以把源程序剩下的工作全部留在假侧，让两侧各自算出**最终的函数返回值**，在选择之后只放一次真正的返回。

<!-- mlir-example: early-scf -->
```text
module {
  func.func private @outside(i32) -> i32
  func.func @early_scf(
      %cond: i1, %x: i32) -> i32 {
    %r = scf.if %cond -> (i32) {
      scf.yield %x : i32
    } else {
      %y = func.call @outside(%x)
        : (i32) -> i32
      scf.yield %y : i32
    }
    return %r : i32
  }
}
```

第一行 `func.func private @outside` 只声明签名，模块里没有这个函数的实现。实验在链接时提供它。

这份翻译之所以成立，是因为真侧离开 `scf.if` 以后，接下来只有函数返回。如果把调用留在外面，真侧也会继续走到它。无论构造器是否正确恢复了插入点，都得由写前端的人判断哪些语句应该在这条路径上发生。

### 换成 arith.select 会多执行哪次调用 {#把它改写成-select-会怎样}

```text
%y = func.call @outside(%x)
  : (i32) -> i32
%r = arith.select %cond, %x, %y : i32
return %r : i32
```

`arith.select` 在两个已经提供的值中选一个。执行到它时，前一行调用早已发生。选中 `%x` 只能让结果不取 `%y`，撤不回这次调用。

让 [`outside`](../../../../../examples/mlir/ir-construction/src/runtime.c) 记下来过几次、收到了什么，然后原样返回输入。对输入 10，[三份实际执行结果](../../../../../examples/mlir/ir-construction/results/paths.json)如下。

| 程序 | 条件为真 | 条件为假 |
|---|---|---|
| 两个块分别返回 | 返回 10，无调用 | 返回 10，调用一次 `outside(10)` |
| 调用留在 else | 返回 10，无调用 | 返回 10，调用一次 `outside(10)` |
| 先调用再 select | 返回 10，**多调用一次** `outside(10)` | 返回 10，调用一次 `outside(10)` |

六个返回值完全一样。若只按返回值判断程序是否正确，三份程序就无法区分了。

回看上一章的有符号最小值，两个候选数在比较前都已经拿到了，可以直接写 `arith.select %less, %a, %b : i32`。困难在于，为了改用 `select`，是否还要把原本只在一侧做的工作提前。即便没有可见写入，也要考虑无效访问、提前出错或不终止等情况。可以安全提前时，还要单独判断多做的计算划不划算。

## 从 scf.if 到显式分支与汇合块 {#把结构化选择展开一次}

最后检查第一章留下的那一步。对[同一份模块](../../../../../examples/mlir/ir-construction/results/choose.mlir)运行 `mlir-opt --convert-scf-to-cf`。在 LLVM 20.1.8 的[转换结果](../../../../../examples/mlir/ir-construction/results/choose-cf.mlir)中，原来假侧的 `scf.yield %x` 变成了 `cf.br ^bb3(%arg1 : i32)`。`%arg1` 就是输入 x。真侧传的是加法的结果 `%0`。接着出现下面几行。

```text
^bb3(%1: i32):
  cf.br ^bb4
^bb4:
  return %1 : i32
```

手写版本在汇合块就返回了。这里为什么又多跳了一次？

看[这版转换的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp#L390-L445)。它先把 `if` 后面的工作拆到单独的块，这里是 `^bb4`。对于有结果的选择，它另建 `^bb3`，用块参数接收原来的各项结果，再转到那段剩余工作。两个区域的 `yield` 改写成指向 `^bb3` 的分支，原来使用 `if` 结果的地方则改用 `%1`。

为什么从 `^bb3` 去 `^bb4` 没有再传一次实参？因为到 `^bb4` 的每条路径都经过 `^bb3`，它的参数 `%1` 在这里已经可用。上一章用来判断能否直接取原输入的支配关系，也解释了转换工具生成的这条边。

从外层看，结构化选择把“进入哪一侧、在哪里结束、交出几项结果”集中在一条操作上。展开以后，要沿后继、实参和块参数把它们重新联系起来。两份程序里仍然能追到同一次计算，只是编译器能直接读出的信息变了。第一章保留块内矩阵乘法，也是为了让下一步变换能直接认出它需要的结构。

<details>
<summary>当选择产生零个或多个结果时</summary>

`scf.if` 一直有 then 和 else 两个区域。then 有一个块。没有结果时可以省略 else，此时 else 区域为空。下面只在条件成立时写入一处内存，外面没有人需要接收值。简洁写法还允许省略可自动补出的空 `scf.yield`。

<!-- mlir-example: if-no-result -->
```text
module {
  func.func @maybe_store(
      %enabled: i1,
      %buffer: memref<1xi32>, %x: i32) {
    %zero = arith.constant 0 : index
    scf.if %enabled {
      memref.store %x, %buffer[%zero]
        : memref<1xi32>
      scf.yield
    }
    return
  }
}
```

一旦要求结果，else 也必须有一个块。两侧都要按相同的位置提供相应数量和类型的值。这里 `%r:2` 给两个结果起了同一组名字，后缀 `#0` 和 `#1` 分别取其中一项。

<!-- mlir-example: if-multiple -->
```text
module {
  func.func @maybe_swap(
      %swap: i1, %a: i32, %b: i32)
      -> (i32, i32) {
    %r:2 = scf.if %swap -> (i32, i32) {
      scf.yield %b, %a : i32, i32
    } else {
      scf.yield %a, %b : i32, i32
    }
    return %r#0, %r#1 : i32, i32
  }
}
```

调换两个同类型结果的次序，验证器未必看得出来。换成下面的 `i64` 则直接违背了选择声明的结果类型。

<!-- mlir-invalid: if-yield-type | should match input type -->
```text
module {
  func.func @bad_if(
      %cond: i1, %x: i32, %y: i64)
      -> i32 {
    %r = scf.if %cond -> (i32) {
      scf.yield %x : i32
    } else {
      scf.yield %y : i64
    }
    return %r : i32
  }
}
```

</details>

再看最初的 `@choose_scf`。沿着 `%selected` 往回查，会找到 `scf.if`。沿着 `%x` 去找使用它的操作，却只会遇到真侧的加法与假侧的 `scf.yield`。两者都在 `scf.if` 里面，选择操作自己直接读取的只有条件。[第七章](./symbols.md)会用 C++ 把这几种关系分别查出来。

一次选择把当前路径的值交给后续计算。若计算需要重复，交出去的值还有可能成为下一轮的输入。这时得同时解释第一次从哪儿拿、最后一次往哪儿交，以及一次都没执行怎么办。

[继续读循环携带的值](./loop-carried-values.md)　[选读 · 多块区域与多路选择](../../../../notes/compile/mlir/dialects/scf/regions_switch.md)　[SCF 操作定义](https://mlir.llvm.org/docs/Dialects/SCFDialect/)　[select 语义](https://mlir.llvm.org/docs/Dialects/ArithOps/#arithselect-arithselectop)
