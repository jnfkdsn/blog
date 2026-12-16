---
description: 从 Operation 的通用结构出发，区分包含、使用、执行和符号引用，再看隔离边界。
keywords: SymbolTable、IsolatedFromAbove、可见性、符号重命名
title: 符号表、作用域与区域隔离
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

<script setup>
import OperationView from './OperationView.vue'
</script>

# 符号表、作用域与区域隔离

<span id="符号与隔离"></span>

第五章把一次提前返回写成了两种形式。其中有一行，条件为假时才执行。

```text
%y = func.call @outside(%x) : (i32) -> i32
```

给编译器写一个小工具，找出谁用到了 `%x`，再找出谁用到了 `@outside`。两次查询都会找到这一行。可第一次能从 `%x` 顺着使用记录直接找过来。第二次，走到 `func.func private @outside(i32) -> i32` 就会发现，**这个声明连一个 SSA 结果都没有**。从哪里开始找它的使用者？

在回答这个问题之前，值得把前几章里沿着 IR 走过的几条路放到一起。它们各自能带我们走到哪里？

## 区分包含、使用和执行关系 {#同一份程序里的三种关系}

先回到[有结果的选择](./region-results.md)。图中把条件和选择结果简写成 `%c` 和 `%r`。先看 `scf.if` 里面有什么，再看谁直接使用 `%x`。最后，只走一遍假侧。

<OperationView />

**包含关系**让我们从 `scf.if` 走进它拥有的两个区域，再走进每个块，枚举里面的操作。两侧都要检查，编译器才知道有哪些代码。反过来，从加法沿所在块、所在区域向外走，第一个遇到的父操作就是 `scf.if`。

**使用关系**把某个输入位置连到它引用的值上。入口参数 `%x` 用在加法和假侧的 `yield` 上。它们在不同的块里，两个输入位置都直接指向同一个定义。在[实际的 C++ 查询](../../../../../examples/mlir/ir-construction/src/model.cpp)里，`fn` 是 `@choose_scf`，它的参数 0 是条件，参数 1 才是 x。

```cpp
Value x = fn.getArgument(1);
for (Operation *user : x.getUsers())
  out << "  x used by " << user->getName()
      << " inside "
      << user->getParentOp()->getName()
      << "\n";
```

```text
x used by scf.yield inside scf.if
x used by arith.addi inside scf.if
```

两行的尾部都是 `scf.if`，开头却没有一行是它。`scf.if` 自己的输入列表里只有条件。编译器如果想知道“把整个选择搬到别处还得带上哪些值”，只看选择自身的操作数会漏掉 x。得把内部的使用也看一遍，挑出那些定义在外面的值。

**执行关系**又是另一回事。上面先打印了假侧的 `yield`，既不表示它在加法之前执行，也不表示它更可能被执行。一次调用中这两条操作甚至不会同时执行。要回答哪条路走得通，得看条件和 `scf.if` 对两个区域的规定。在第四章的显式分支里，则要读终结操作的后继和它传去的实参。

还可以从 `return %r` 倒着走。沿使用关系到达定义 `%r` 的 `scf.if`，这一步十分直接。再想知道假侧交给它的值，得进入相应区域，找到最后的 `yield` 并读它的输入。**一次普通的“找定义”在这里已经走完了。** 接下来的推理用到了选择操作的语义。

## 一条 Operation 能告诉我们什么 {#所有操作共有的结构}

把遇到的几条操作交给同一段遍历程序。下表截取自[逐项查询结果](../../../../../examples/mlir/ir-construction/results/model.txt)。数的是操作自己拥有的输入位置、结果、区域与块后继。数字只针对这里的实例。分支取第四章选较小值的版本，循环取第六章求和的版本，其余几行都取自 `@choose_scf`。

| 操作 | 输入 | 结果 | 区域 | 后继 |
|---|---:|---:|---:|---:|
| `arith.addi` | 2 | 1 | 0 | 0 |
| `scf.if` | 1 | 1 | 2 | 0 |
| `scf.for` | 4 | 1 | 1 | 0 |
| `cf.cond_br` | 3 | 0 | 0 | 2 |
| `func.return` | 1 | 0 | 0 | 0 |
| `func.func` | 0 | 0 | 1 | 0 |

对任意一条 `Operation *op`，这四列分别来自 `getNumOperands()`、`getNumResults()`、`getNumRegions()` 和 `getNumSuccessors()`。值有类型，可以从每个输入继续找到定义，也可以从每个结果往后查使用。后继是同一个区域里的目标块。`scf.if` 能选择两段程序，却没有显式的块后继。`cf.cond_br` 恰好相反，自己不拥有两侧的代码。即使两个后继位置指向同一个块，它仍然有两个后继位置。

这张表能描述形状，还认不出加法和乘法。再拿起一条调用，看看通用写法怎样补上缺的信息。

```text
%y = "func.call"(%x) <{callee = @outside}>
    : (i32) -> i32
```

`func.call` 是操作名。圆括号里只有一个直接输入。冒号后先列输入的类型，再列结果的类型。`callee` 记录这次要调用谁。给它换一个同签名的函数，上表四列数字和类型全都不变，程序却可能做完全不同的事。

在 20.1.8 的通用打印中，`<{…}>` 这一栏列出操作自身定义的一组静态信息，叫作 Properties。这里的 `callee` 是保存在其中的符号引用属性。还有独立的属性字典 `{…}`，可以附上额外信息。操作也有位置 `Location`，第三章的 `loc("add.toy":2:18)` 就用它指回了源程序的加号。需要查存储方式时再读[类型与属性](../../../../notes/compile/mlir/core/types_attributes.md)。

读到陌生方言，即便只认识这些公共结构，也能画出包含和使用关系，找到显式跳转。至于某个区域会执行零次、一次还是多次，哪一个输入能改写内存，得再查具体操作的定义或它向通用算法提供的接口。例如 [SCF 的定义](https://mlir.llvm.org/docs/Dialects/SCFDialect/)才告诉我们上章 `scf.condition` 在条件为假时把值送到了哪里。

## 从符号引用到直接调用与间接调用 {#函数名指向什么}

现在回来看 `@outside`。`func.func` 给模块登记了一个名字和一个签名，函数的声明没有入口块。`func.call` 把这个名字作为**符号引用**保存起来。模块是这里的符号表（SymbolTable），负责从名字找到直接放在它里面的那项声明。调用的参数和结果得按顺序与签名相符。只有声明时，即使所有类型都对得上，我们也看不出调用有没有写日志。

把被调函数也写进模块，就可以沿着名字一直找到函数体了。下面的 `@step` 把输入加一。上面两个函数分别用两种方式调用它。

<!-- mlir-example: symbols-forward-call -->
```text
module {
  func.func @direct(%x: i32) -> i32 {
    %r = func.call @step(%x) : (i32) -> i32
    return %r : i32
  }
  func.func @indirect(%x: i32) -> i32 {
    %f = func.constant @step : (i32) -> i32
    %r = func.call_indirect %f(%x)
      : (i32) -> i32
    return %r : i32
  }
  func.func private @step(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %y = arith.addi %x, %one : i32
    return %y : i32
  }
}
```

看 `@direct`。调用发生时，把调用者的 `%x` 所代表的整数交给被调函数的入口参数。两个参数恰好都叫 `%x`，它们属于不同的块。被调函数的 `return` 把加一的结果交还给这次调用，成为调用者那边的 `%r`。`@step` 写在后面也能找到，符号表允许前向引用。

再看 `@indirect`。`func.constant` 从符号得到一个函数类型的 SSA 值 `%f`，到这里还没有做加法。真正调用发生在下一行。`func.call_indirect` 有两个直接输入，第一个告诉它调谁，第二个才是传给那个函数的整数。后面的 `(i32) -> i32` 描述被调函数的签名。

这次查找 `@step` 的引用，会找到一条 `func.call` 和一条 `func.constant`。要继续追到间接调用，再从 `%f` 的使用列表走一步。如果 `%f` 来自一个块参数，两条边可以分别传入不同函数。只看这一条间接调用，目标可能已经不止一个。

至此有了第四种关系。模块里的三个函数在包含树上是并列的。按符号引用走，能从两个函数内部走到同一个定义。按调用关系画图，本例的两条调用边都通向 `@step`，其中一条还需要沿 SSA 值追踪。把函数值取出来却从不调用，仍会留下符号引用，却不会产生那次调用。

## 区域隔离怎样限制对外层值的捕获 {#为什么能在分支里用-却不能在函数里用}

前面看到，选择里的加法可以直接引用外面的 `%x`。这种从外层取用已有值的做法叫**捕获**。如果把一个常量放到模块开头，所有函数都能照样拿来用吗？

<!-- mlir-invalid: symbols-isolation | outside the region -->
```text
module {
  %outside = arith.constant 7 : i32
  func.func @bad_capture() -> i32 {
    return %outside : i32
  }
}
```

这里的 `func.func` 带有 `IsolatedFromAbove` 约束。函数体里不能直接使用定义在这条函数操作外的 SSA 值。即便常量写在最前面，验证也会报告 `outside the region`。可以把常量建在函数内，也可以在调用时显式传参。入口参数就定义在函数里面，分支仍能合法使用它。

这条限制和 `@outside` 一点也不冲突。沿着 `@outside` 查找函数时没有跨边界接上一根 SSA 使用链。假设很多函数都能直接捕获同一个外部常量，两个编译线程各自改写自己的函数，也可能同时更新同一个外部值的使用列表。隔离减少了这种共享修改。涉及符号表的更新还需要另行协调。

## 嵌套符号表里的两个同名函数 {#两个同名函数}

给刚才的模块再放进一个带名字的模块 `@lib`，里面也定义 `@step`，这次把参数原样返回。下面是[完整输入](../../../../../examples/mlir/ir-construction/inputs/names.mlir)中新加的部分。

```text
  module @lib {
    func.func nested @step(%x: i32)
        -> i32 {
      return %x : i32
    }
    func.func @inner(%x: i32) -> i32 {
      %r = func.call @step(%x)
        : (i32) -> i32
      return %r : i32
    }
  }
  func.func @mark()
      attributes {demo.ref = @lib::@step} {
    return
  }
```

从 `@inner` 里的调用出发，首先遇到的符号表是 `@lib`。于是这里调用内层 `@step`。外面的 `@direct` 在另一张表里找，得到的仍然是加一的函数。同一张表里不能用同一个名字登记两项定义。

`@mark` 上的 `demo.ref` 是为观察查找而附加的属性。路径 `@lib::@step` 要先从外层表找到 `@lib`，再进入它的表查 `@step`。[查询程序](../../../../../examples/mlir/ir-construction/src/model.cpp)把 `@mark` 作为查找起点，比较返回的操作对象，确认这条路径与 `@inner` 的调用找到了同一项定义。

```cpp
auto path = mark->getAttrOfType<
    SymbolRefAttr>("demo.ref");
if (!path)
  return 1;
Operation *target =
    SymbolTable::lookupNearestSymbolFrom(
        mark, path);
```

这是显式做的一次查找。`demo.ref` 本身没有定义调用行为。通用符号路径可以有多段，`func.call` 的 `callee` 要求的是 `FlatSymbolRefAttr`，只接收一个名字，不能把这条路径照抄到 `func.call` 里。

<details>
<summary>拿掉内层的定义，会继续往外找吗？</summary>

<!-- mlir-invalid: symbols-nested-lookup | does not reference a valid function -->
```text
module {
  func.func private @outside()
  module @inner {
    func.func @caller() {
      func.call @outside() : () -> ()
      return
    }
  }
}
```

`@inner` 的表里没有 `@outside`，这次查找就在这里失败。把外面的声明挪到更靠前的位置没有用。这里和顺着词法作用域逐层找局部变量的规则不同。一个模块要调用外部实现，可以在自己这张表里放入相应的函数声明，另由链接或运行环境提供实现。

</details>

查找的起点和允许谁来引用，还要分开看。

| 可见性 | 能从哪里引用 |
|---|---|
| `private` | 限于当前符号表内。这里的外层 `@step` 只供本表使用 |
| `nested` | 可以通过逐层具名且非私有的父符号表访问。引用仍须留在可见 IR 范围内 |
| `public` | 默认。可见 IR 之外也可能有人引用它 |

`private` 既能写在有函数体的定义上，也能写在 `@outside` 这样的声明上。是否有函数体、符号的引用范围和最终系统怎样找到机器代码，是三件要分别查的事。

## 给符号改名，哪些引用要跟着改 {#真的改一次名字}

假设要把外层 `@step` 改名为 `@advance`。只改定义，原来的 `func.call` 和 `func.constant` 都失去了目标。全文替换，又会误改 `@lib` 里的另一项定义。我们已经有办法准确表达这次修改的范围了。

```sh
runs/build/model inputs/names.mlir
runs/build/model inputs/names.mlir --rename
```

[这段程序](../../../../../examples/mlir/ir-construction/src/model.cpp)先在外层建 `SymbolTable table(mod)`，找到要改的 `step`，确保新名字没有占用，再调用 `table.rename(step, "advance")` 并检查返回值。[改名后的模块](../../../../../examples/mlir/ir-construction/results/renamed.mlir)里，`func.call` 和 `func.constant` 里引用外层函数的名字都跟着改了，`call_indirect %f` 这一行原样保留。`@lib::@step` 也原样保留。

查某个已知符号的使用可以用 `SymbolTable::getSymbolUses`。它有可能无法确定全部使用，这和查明范围内确实没有使用不同。对于公开的函数，还要考虑范围外的调用者。仅凭 `func.func` 没有 SSA 结果就删掉它，连本章最初的那次调用都会丢掉目标。

<details>
<summary>一次真实的同名冲突发生在 MLIR 之外</summary>

把外层三个函数取出来，编译成 Linux 共享库。MLIR 验证顺利通过，第一次在宿主进程里调用却失败了。在这台机器上，动态链接器的绑定记录显示，库里对 `step` 的调用被解析到了 `libc.so.6` 的同名函数。两者的调用约定并不相容。

回看生成物，MLIR 的 `private` 没有在这条转换路径上把 `step` 变成仅限当前目标文件使用的局部符号。[实验脚本](../../../../../examples/mlir/ir-construction/run.py)链接这个测试库时加了 [`-Wl,-Bsymbolic-functions`](https://sourceware.org/binutils/docs/ld/Options.html)，让库内对本库已定义函数的引用优先绑定到本地。现在改名前后、直接和间接两种写法，传入 10 都交回 11。

这项选择只服务于这个受控实验。依赖动态替换函数的程序需要保留自己的链接约定。诊断时也值得先确认出错发生在哪一步，给 MLIR 的符号查找换个起点，并不能修正动态链接器已经作出的选择。

</details>

下一章回到源程序。里面也会出现两个同名的 x。前端已经判定每一次读取指的是哪条声明。接下来要解决的，是这条声明在**当前这条路径**上对应哪个值。

[下一章 · 从语法树生成带块参数的 SSA](./from-tree.md)　[函数与调用](https://mlir.llvm.org/docs/Dialects/Func/)　[符号表的规则](https://mlir.llvm.org/docs/SymbolsAndSymbolTables/)　[Operation 的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Operation.h)　[重命名的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/SymbolTable.cpp#L223-L244)
