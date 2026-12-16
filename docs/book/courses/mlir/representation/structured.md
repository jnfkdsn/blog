---
description: 将尚未生成的语句交给能到达它们的分支，沿着两层选择推演构造器的递归。
keywords: continuation、结构化控制流、代码膨胀
title: 在嵌套的 scf.if 中处理提前返回
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

# 在嵌套的 scf.if 中处理提前返回

<span id="让提前返回穿过嵌套的区域"></span>

[上一节的跳转版](./from-tree.md#内层的分支会改变外层的出口)有个很方便的性质。碰到源程序中的 `return`，直接在当前函数块里生成 `func.return`，这一条路就处理完了。

现在把两侧放进 `scf.if` 的区域里。区域应该用 `scf.yield` 把结果交给包围它的操作。即便把要返回的值交出去了，`scf.if` 后面的操作仍然会执行。怎样才能表达“整个函数到此结束”？

## scf.if 交出变量的新值，还是函数的返回值 {#同一个-if-可以交付两种不同的结果}

先看两侧都能继续的 `update`。在创建 `scf.if` 之前，构造器先从树里找出分支内可能写到的外层声明，给每一项留一个结果。`update` 需要一个 `i32` 结果，`shadow` 只改了内部声明，不需要结果。两侧各从同一个外层环境出发，在各自的区域里生成语句，按相同次序交出更新值。回到外面，用这些结果更新表，继续生成公共的下一句。

这里与显式跳转版的构造次序有所不同。显式跳转版可以在生成两侧后直接比较两个 `Value`。这份结构化构造器在创建 `scf.if` 时就要给出结果类型，因此先根据哪些声明被写过，保守地预留结果。即使两侧最后都把 x 赋成同一个已有的值，预留的结果也可以保留下来。

再看一侧会提前返回的 `early`。现在两边要回答的问题变了。让整个选择直接计算**这次函数调用的最终结果**。遇到 `return x` 的一侧已经有答案。走到大括号末尾的另一侧还没有，就接着生成原来排在 `if` 后面的语句。

```text
%r = scf.if %c -> (i32) {
  scf.yield %x : i32
} else {
  %v = func.call @outside(%x)
      : (i32) -> i32
  scf.yield %v : i32
}
return %r : i32
```

这里有两个常被一起说成“回到外面”的动作。生成器写完一个区域，用 `OpBuilder::InsertionGuard` 恢复插入点，接着还能写另一个区域。将来运行用户函数时，走了提前返回的那条路，后面的 `outside` 却不应该执行。**恢复插入点只改变构造器接着往哪里写。** 哪些语句应当写在那里，仍由源程序的路径决定。

## 把剩下的语句写成延续 {#把还没写的语句作为参数}

仅有一次选择时，把剩下的几句放进假侧就够了。嵌套选择有几种不同的“剩下”。在[这份输入](../../../../../examples/mlir/ir-construction/inputs/nested.toy)里，先用手指按住中间那行 `return outside(x)`。

```text
fn nested(c: bool, x: i32) -> i32 {
    if c {
        if x > 0 {
            return outside(x)
        }
        x = x + 1
    }
    outside(x)
    return outside(7)
}
```

如果内层条件为假，要先做 `x = x + 1`，再走到外面的两次调用。外层条件也为假时，跳过加法，直接去做那两次调用。若手指按住的那句已经执行，后面三句都得跳过。

先给两段尚未生成的程序取名字。把控制应该转到哪里也写在段末。

```text
外层之后    outside(x)
            return outside(7)

内层之后    x = x + 1
            继续到「外层之后」
```

每一段都要读 x，却还不知道到时 x 是哪个 SSA 值。因而可以把它写成一个接收环境的函数。给它当前的声明到值的映射，它就能接着生成代码，交回这条路径上整个源函数的结果。这样的“接下来还要做什么”称为**延续**（continuation）。这次它接收的是编译时环境，返回的是 MLIR 的 `Value`。

[构造器](../../../../../examples/mlir/ir-construction/src/from_tree.cpp)里与此相关的接口只有两行。

```cpp
using Resume = std::function<Value(const Env &)>;
Value finish(Code code, Env env, const Resume &resume);
```

`code` 表示当前这层还要处理的语句。`resume` 表示走到本层末尾以后，外面还有什么工作。`finish` 的约定很强，**它要交回代表最终返回值的句柄**。即使传给它的这一层是个空块，也一样。

## 构造器如何把延续交给两个分支 {#从接口推到实现}

遇到普通赋值或不含返回的控制流，`update` 就能更新环境，继续处理同层下一句。遇到 `return e`，计算 e 并直接交出值，连本层余下的语句都不用看。若本层读完了也没遇到返回，则执行 `resume(env)`。顶层没有外面可去，所以最初提供的 `resume` 只报告意外落出函数的错误。

剩下的是可能含有返回的 `if`。下面保留了实际程序的关键几行，外面还包着遍历 `code` 的循环。

```cpp
const Node &n = code.front();
code = code.drop_front();
// 此处处理 n 为含返回的 if 的情形
auto rest = [&](const Env &out) {
  return finish(code, leave(env, out), resume);
};
```

取出 n 以后，`code` 已经指着**这条 if 之后的部分**。`rest` 把它和上一层的 `resume` 一起记住。退出分支时的 `leave` 只保留进入前已有的声明编号，值却要到分支走完后的 `out` 里去取。要是直接用入口的 `env`，外层 x 的赋值就会丢失。

接下来把同一个 `rest` 交给两侧。它们共享的是生成剩余代码的办法，各自传入的环境和写入的区域却可以不同。

```cpp
auto arm = [&](Block *block, Code side) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(block);
  Value v = finish(side, env, rest);
  b.create<scf::YieldOp>(at(n), v);
};
arm(pick.thenBlock(), n.yes);
arm(pick.elseBlock(), n.no);
return pick.getResult(0);
```

最后一行直接返回。假如生成完两侧还继续外面的循环，就会把 `code` 又写一遍。源程序已经结束的路径也会被迫执行这些操作。

这里的 C++ 回调按引用捕获局部变量。两侧都会在这次 `finish` 返回之前构造完，回调也在这段时间内用完。若改成把回调存起来、以后再补区域，就得重新安排被捕获对象的寿命。

## 沿三条路径核对调用与返回 {#把三条路径逐一走完}

回到 `nested`。进入外层选择时，`rest` 代表最后两次调用。进入内层选择时，新 `rest` 代表加法，它的 `resume` 正是刚才那份外层工作。没有写出的 `else` 在树上是空语句序列，恰好会进入 `resume(env)`。

| 正在构造的区域 | 交给后续语句的 x | 实际生成的工作 |
|---|---|---|
| 内层真侧 | 无需继续 | 把 `outside(x)` 的结果直接交出去 |
| 内层假侧 | 先是原值，加一后是新值 | 做加法，再生成外层之后的两次调用 |
| 外层假侧 | 原值 | 生成外层之后的两次调用 |

抽出[生成物](../../../../../examples/mlir/ir-construction/results/source-scf.mlir)的轮廓，给结果改名并省去类型、常量和比较。先从最深的 `yield` 往外读。

```text
%outer = scf.if %c {
  %inner = scf.if %positive {
    %a = call @outside(%x)
    scf.yield %a
  } else {
    %inc = add %x, %one
    call @outside(%inc)
    %b = call @outside(%seven)
    scf.yield %b
  }
  scf.yield %inner
} else {
  call @outside(%x)
  %d = call @outside(%seven)
  scf.yield %d
}
return %outer
```

取 `true, 10`，`%a` 沿着两个 `yield` 成为返回值，日志只有 `[10]`。换成 `true, -1`，`%inc` 是 0，日志是 `[0, 7]`。再把条件改为假，日志变为 `[-1, 7]`。三条路径都只经过最外面的一条 `return`。目标程序中没有任何一次名为 `rest` 的调用。

## 公共出口能省下多少重复代码 {#公共出口到底节省了什么}

原来的 [CF 版本](../../../../../examples/mlir/ir-construction/results/source-cf.mlir)里有三处静态调用。结构化版本有五处，因为最后两次调用在两个区域里各写了一份。两者运行一次都只会调用一次或两次。把已经重复的 SCF 交给 `convert-scf-to-cf`，也不会仅仅因为改成跳转就自动找回公共后缀。

把差异放大。让下列条件连续出现 $k$ 次，最后只写一行 `return outside(x)`。

```text
if c { if x > 0 { return x } }
```

每一组都有两个正常出口。当前生成法在每个出口重新生成剩下的全部语句。设末尾那次调用被写成 $N(k)$ 份，就有 $N(0)=1$，$N(k+1)=2N(k)$。这与条件是否相关无关，生成器还没有分析条件的真假。[实测的静态计数](../../../../../examples/mlir/ir-construction/results/growth.txt)如下。

| 条件组数 | 保留公共块 | 两侧各接后续语句 |
|---|---|---|
| 0 | 1 | 1 |
| 1 | 1 | 2 |
| 2 | 1 | 4 |
| 3 | 1 | 8 |
| 4 | 1 | 16 |
| 5 | 1 | 32 |
| 6 | 1 | 64 |

运行时至多走到末尾一次。增长的是构造工作和静态 IR 的大小。这是**这套翻译算法**的代价，`scf.if` 并没有要求编译器复制后续程序。遇到很长的共享后缀，可以让两侧跳向同一个函数块。若仍希望保留区域结构，也可以让分支额外交出“是否已经返回”的标志，并在外层有条件地继续。这又要安排好哪些值在哪个条件下才有效。

最后还差一项检验。我们数出了调用点，也能逐条解释这些路径。现在[从那三份源文件出发](./source-to-cpu.md)，看它们编译成 CPU 代码以后究竟交回了什么。
