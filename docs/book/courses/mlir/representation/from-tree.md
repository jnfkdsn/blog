---
description: 让生成器决定在哪个块继续，下一次读变量时引用谁。
keywords: AST、SSA 构造、CF、名字绑定
title: 从语法树生成带块参数的 SSA
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

# 从语法树生成带块参数的 SSA

<span id="从一棵语法树构造-ir"></span>

[传统编译原理开篇](../../traditional-compiler/frontend/source-to-function.md)的两个函数都把 7 交给了 `outside`。`shadow` 把 7 存进新声明的局部变量，`update` 却改了形参。现在把[小语言里的初值](../../traditional-compiler/frontend/names-and-types.md)从 7 换成 `x + 1`。这样第 3 行还得先读一次 x，生成器既要选对从哪里读，也要选对把结果交给谁。先看第一版 [shadow](../../../../../examples/mlir/ir-construction/inputs/shadow.toy)。`outside` 会记下收到的整数，再原样返回它。

```text
fn shadow(c: bool, x: i32) -> i32 {
    if c {
        var x: i32 = x + 1
        outside(x)
    }
    return x
}
```

把第 3 行换成 `x = x + 1`，函数改名叫 [update](../../../../../examples/mlir/ir-construction/inputs/update.toy)。传入 `true, 10`，两次都算出 11，也都记录了 11。`shadow` 最后返回 10，`update` 却返回 11。差别到离开大括号时才显出来。

[前面手写的构造器](../../../../../examples/mlir/ir-construction/src/choose.cpp)事先就知道该给出口加一个参数。现在把这两段程序分别交给前端，得到两棵语法树。我们要写一个能处理这两棵树的生成器，让它自己算出**接下来在哪个块里写，最后那次读 x 要用哪个值**。

## 声明已经绑定，还缺哪个值 {#树已经告诉了我们什么}

用[传统编译原理里的前端](../../../../../examples/traditional/toycc/frontend/tree.py)做名字绑定和类型检查。它从已经分好语句的树开始。参数 c 和 x 的声明编号分别是 0、1。再遇到一条局部声明，就给它一个新编号。右侧初始化式先在原来的作用域里求值。

```text
shadow 的真侧       update 的真侧
写 2 ← 读 1 加一    写 1 ← 读 1 加一
outside(读 2)       outside(读 1)

离开 if 之后，两棵树都是 return(读 1)
```

```text
('write', 2,
    ('+', ('read', 1), ('const', 1)))
('write', 1,
    ('+', ('read', 1), ('const', 1)))
```

这两项分别是绑定后两棵树中第 3 行的节点，打印时省略了类型和行号。`write` 的第一个参数已经告诉生成器该改哪一项。再看两个函数末尾的 `return`。两次读都指向**各自函数的第二个形参**，在各自的树里都记作 1。但在 `update` 里，最后读到什么还取决于走了哪条路。知道“读哪条声明”，仍然需要知道“这条声明现在用哪个值表示”。

在[普通控制流图](../../traditional-compiler/control-flow/from-tree.md)里，生成器可以写一条“读取位置 1”。执行器到达这条指令时，位置 1 里已经装好了这次该用的整数。现在要直接生成静态单赋值形式（SSA），`return` 的输入必须在**编译时**就指向某一个定义。我们手上有入口块参数、加法结果，还有需要时可以建立的块参数。

## 用环境记录每处声明当前的 SSA 值 {#带着一张表向前生成}

给每个尚可继续写入的块配一张表。键是声明编号，值是到达这里时代表该声明的 MLIR `Value`。在[生成器源码](../../../../../examples/mlir/ir-construction/src/from_tree.cpp)里，它叫 `Env`。

```cpp
using Env = std::map<int, Value>;
```

```cpp
Block *entry = fn.addEntryBlock();
Env env{{0, entry->getArgument(0)},
        {1, entry->getArgument(1)}};
```

方便起见，暂时把两个入口参数叫作 `%c` 和 `%x`。现在真侧有一条写入，编号可能是 2，也可能是 1。沿着 `x + 1` 这棵小树走一遍。

1. 遇到读 1，查表拿到 `%x`。这一步没有发出任何操作。
2. 遇到字面量 1，构造一条常量操作，得到 `%one`。
3. 拿着两个结果构造 `arith.addi`，得到 `%inc`。直到此时才更新左侧编号对应的表项。

```cpp
Value v = expr(n.args.at(0), env);
if (n.op == "write")
  env[n.number] = v;
```

把 `env[1]` 换成 `%inc` 是在编译器自己的表里换了一个句柄。先前发出的加法仍然读 `%x`，早先的使用没有跟着变。处理 `outside(x)` 这样的独立表达式时，照样生成调用，只是不用把结果写进表里。删掉调用就会漏掉一次记录。

条件分支使这张表分成两份。先生成真侧时，无权改掉留给假侧的表。下面只列 x 相关的表项。

| 生成到哪里 | `shadow` | `update` |
|---|---|---|
| 分叉之前 | 1 → `%x` | 1 → `%x` |
| 写入后 | 1 → `%x`<br>2 → `%inc` | 1 → `%inc` |
| 退出真侧 | 1 → `%x` | 1 → `%inc` |
| 退出假侧 | 1 → `%x` | 1 → `%x` |

作用域退出时，丢掉作用域内新声明的编号。对进入之前已有的编号，要带出它们**现在的值**。若把整张表恢复成进入前的快照，`shadow` 碰巧正确，`update` 的赋值却被撤销了。

```cpp
Env leave(Env outer,
          const Env &inner) {
  for (auto &[d, v] : outer)
    v = inner.at(d);
  return outer;
}
```

## 一段语句交还哪个块和哪份环境 {#一段语句交还什么}

现在把视线从单个表达式移到一段语句。处理 `if` 的时候，生成器先建左右两个块，写下条件跳转，再分别递归生成两侧。它还不知道每一侧最后会停在哪个块。

```cpp
struct Open {
  Block *block;
  Env env;
};
```

`sequence` 接收语句、起始块和一份环境。它的约定是，若还有路径能够执行下一句，就交还一个**末尾还没有终结操作的块**和一份在那里有效的环境。多条继续路径需要在交还前汇成一条。若所有路径都已经返回，就交还空指针。

```cpp
Open p = sequence(n.yes, left, env);
Open q = sequence(n.no, right, env);
if (!p.block) return q;
if (!q.block) return p;
```

没写 `else` 时，`n.no` 是空序列。它交还一个还能写入的块和原环境。空语句序列与已经返回，在这里有完全不同的含义。

### 两侧都继续，哪些值需要块参数 {#两侧都能继续}

这才走到为 `if` 建汇合块的地方。逐项比较刚才那张表最后两行。`shadow` 两侧对声明 1 的回答完全相同，下一句可以直接用 `%x`。`update` 两侧给出不同的定义，于是给汇合块加一个 `i32` 参数，规定左边传 `%inc`，右边传 `%x`。

```text
shadow         update
左 → ^join     左 → ^join(%inc)
右 → ^join     右 → ^join(%x)

^join:         ^join(%selected):
  return %x      return %selected
```

下面是实际建立参数的循环。`env` 起初是分叉前的环境。`a` 和 `z` 分别收集两条边的实参，`v` 引用将要交给后续语句的表项。

```cpp
for (auto &[d, v] : env) {
  Value x = p.env.at(d),
        y = q.env.at(d);
  if (x == y) {
    v = x;
  } else {
    a.push_back(x);
    z.push_back(y);
    v = join->addArgument(
        x.getType(), loc);
  }
}
```

同一次遍历决定块参数、左边实参和右边实参的排列。即使两个变量的类型都叫 `i32`，也能保证第一个参数从两条边接收的都是同一条声明的当前值。两条 `cf.br` 要分别写到 `p.block` 和 `q.block` 的末尾。

这里的 `x == y` 比较的是同一个 SSA 定义。看[生成结果](../../../../../examples/mlir/ir-construction/results/trees-cf.mlir)中的 `@same`，它的两侧各写了一次常量 1。人能看出数值相等，生成器见到的却是两条常量操作的不同结果，仍然传了一个块参数。这种做法允许多传值，也还没有判断后面的语句会不会再读它。减少冗余和在任意控制流图上系统地构造 SSA，都可以另作研究。

### 分支提前返回时，怎样确定后续语句的插入位置 {#只有一侧能继续-或两侧都不能继续}

换成下面的两行。

```text
if c { return x }
return outside(x)
```

生成真侧时，构造器写入 `func.return`，交还空指针。假侧什么都没写，交还原来的右块。上面那句 `if (!p.block) return q;` 于是让下一行的调用直接写在右块。真侧既不用跳到汇合点，也不提供任何实参。

再给 `if` 加上 `else { return x + 1 }`，两侧都交还空指针。生成这段语句的工作到此结束。无论源码后面还有几行，都没有一条路径能继续到达那里。

### 内层的分支会改变外层的出口

只用单层分支，很难看出为什么要特意交还一个块。下面这段程序让左边进去时的块和从左边出来的块分开了。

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

沿着[生成的块编号](../../../../../examples/mlir/ir-construction/results/trees-cf.mlir)读。左边刚开始是 `^bb1`，生成内层条件后，它已经以条件跳转结束。内层真侧 `^bb3` 直接返回，只有 `^bb4` 能继续做加法。因此外层拿到的 `p.block` 是 `^bb4`。如果还往 `^bb1` 末尾添加一条跳转，就会在已有的终结操作后面又写一条。

![外层的真侧从 bb1 开始，内层真侧在 bb3 返回。只有 bb4 和 bb2 还能继续，分别把加一的结果和原值传到 bb5。](./images/nested-exits.svg)

汇合处只有 `^bb4` 和 `^bb2` 两个来源。拿 `true, −1` 走一遍，依次记下 0、7，交回 7。换成 `false, −1`，也交回 7，记录却变成 −1、7。只查返回值，根本看不出汇合时传错了 x。换成 `true, 3` 则只记 3，直接交回 3。

我们真的改了一条边。让 `^bb4` 传回入口的 x，保留加法，也不动两个调用。输入 `true, −1` 时，[改动前后的日志](../../../../../examples/mlir/ir-construction/results/wrong-nested.txt)分别为 `[0, 7]` 和 `[−1, 7]`。这一次，连调用次数也查不出错。必须看传给调用的值。

## 回边还没生成，怎样先写循环头

分支合流时，可以等两侧都写完再比较环境。循环却有一个先后次序上的困难。要生成 `i < 3`，先得知道此刻的 i 用哪个值。要知道第二次来的 i，又得先写完循环体。

```text
fn count(c: bool, x: i32) -> i32 {
    var i: i32 = 0
    while i < 3 {
        x = x + 1
        i = i + 1
    }
    return x
}
```

这里保留统一的函数签名，`c` 没有用到。先读一遍树，找出循环体可能修改的外层声明。按编号排列，得到 x、i。先给这两项各留一个循环头参数，**参数的定义现在就可以用，回边的实参稍后再填**。

```cpp
b.create<cf::BranchOp>(
    loc, head, values(ids, env));
for (int d : ids)
  env[d] = head->addArgument(
      env.at(d).getType(), loc);
```

先把旧环境里的 `%x` 和常量零写到入口那条边上。接着换掉环境里的两个句柄。判断和循环体都从这两个新参数读值。循环体末尾得到另一张表 `end.env`，从中按原顺序取出两个新值，送回循环头。出口继续用**判断时的环境**。假如循环推广到可变上界，第一次判断就可能退出。那时循环体里的两个加法还一次都没有发生。

这是[生成的跳转版本](../../../../../examples/mlir/ir-construction/results/trees-cf.mlir)里 `@count` 的主体。只改了名字，合并展示两个相同的常量 1，并省去常量定义。

```text
    cf.br ^head(%x, %zero : i32, i32)
^head(%a: i32, %i: i32):
    %test = arith.cmpi slt, %i, %three
        : i32
    cf.cond_br %test, ^body, ^exit
^body:
    %b = arith.addi %a, %one : i32
    %j = arith.addi %i, %one : i32
    cf.br ^head(%b, %j : i32, i32)
^exit:
    return %a : i32
```

回到第六章的方法，设进入函数时的 x 是 $x_0$。每次到达循环头，两个参数满足 $a=x_0+i$。入口交出 $(x_0,0)$，回边同时把两项加一，关系保持成立。出口时 $i=3$，因此返回 $x_0+3$。把回边第一个位置[改成仍传 `%a`](../../../../../examples/mlir/ir-construction/results/wrong-count.txt)，下标会照常到达 3，函数却交回 $x_0$。

同一棵树也能生成[结构化循环](../../../../../examples/mlir/ir-construction/results/trees-scf.mlir)。这里直接保留 `while` 的求值顺序。before 用当前的 x、i 检查条件，`scf.condition` 把这对值送给 after 或送出循环。after 算出两个新值，再一起 `yield` 回去。展开[这一份生成物](../../../../../examples/mlir/ir-construction/results/trees-scf-cf.mlir)，可以再次找到分别从入口与回边进入的两个块参数。

<details>
<summary>为什么不一律生成 scf.for</summary>

这个例子初值、步长和上界都很简单，可以专门认出计数形式。但同一个生成器还要翻译 `@steps`。它把条件写成 `outside(i) < x`。若 x 为 3，检查条件时依次记录 `[0, 1, 2, 3]`。若 x 为 0，也要记录 `[0]`。把调用移到一个只做三轮或零轮的 `for` 循环体里，就漏掉了最后一次检查。识别计数循环的变换还得解释怎样保留这次调用。

</details>

<span id="如果要保留-if-的结构"></span>

到这里，显式跳转版已经能利用每条路径留下的环境。还有一类程序值得专门回头看。`nested` 在内层直接返回，有两条路继续执行公共的两句。把分支换成 `scf.if`，区域要把控制权交还给父操作。[怎样让已经返回的那一路跳过后面两句？](./structured.md)

<span id="让不同的错误在不同地方暴露"></span>
<span id="留一段没见过的程序"></span>

也可以直接看[从文件编译到 CPU 的验证](./source-to-cpu.md#让不同的错误在不同地方暴露)，或进入[本章的独立构造练习](./source-to-cpu.md#留一段没见过的程序)。
