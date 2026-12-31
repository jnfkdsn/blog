---
description: 从加法的操作数查到定义和使用链。把模块重新解析，区分对象身份、类型相等与结构对应。
keywords: Operation、Region、Block、Value、OpOperand、OpResult、BlockArgument、use-def、def-use、SSA 使用链、MLIRContext、类型唯一化、对象身份、结构等价、OperationEquivalence
title: MLIR 的对象模型与定义使用关系
updated: 2027-01-01
pageClass: compact-tables mlir-intro
---

# MLIR 的对象模型与定义使用关系

<span id="从文本到对象"></span>

先给编译器写一个很小的查询，标出哪些整数加法直接用到了常量 1。看到上一章真分支里的这行，很容易认出它是一条整数加法。

```text
%inc = arith.addi %x, %one : i32
```

光看这一行就能断定它加的是 1 吗？`%one` 完全可能是一个恰好叫这个名字的函数参数。反过来，一个常量 1 打印出来也可能叫 `%0`。我们得去找第二个输入的**定义**。

查询分两段。先从模块往里走，访问所有的加法。找到加法以后，转而沿着输入去查它引用的值。这两条路都能在内存里直接走，MLIR 为它们保存了不同的关系。

## 沿操作、区域和块找到一条加法 {#一条加法放在哪里}

把刚才选择的真侧单独做成一个函数。这个函数每次都返回输入加一的结果。

<!-- mlir-example: ir-model-1 -->
```text
module {
  func.func @add_one(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %y = arith.addi %x, %one : i32
    return %y : i32
  }
}
```

先把加法定位到这个函数里。最外面的 `module` 本身也是一个操作，全名 `builtin.module`。它拥有一个**区域**（Region），区域里有一个**块**（Block），块里只有一项函数定义 `func.func`。

进到函数里又出现了同样的结构。函数拥有表示函数体的区域，这里只有一个入口块。它接收参数 `%x`，按顺序保存常量、加法和返回三条操作。读文本时看不见入口块的标签，块本身仍然存在。

<div class="ir-pair">
  <div><img src="./images/ir-relations.svg" alt="函数拥有函数体区域，入口块中的第二条操作是加法"/></div>
  <div><img src="./images/ir-relations.svg" alt="加法的输入分别来自块参数和常量操作，它的结果供返回操作使用"/></div>
</div>

第一幅图的外框回答“这条加法放在哪里”。函数可以有多个块，块里还可以有带区域的操作。无论嵌套多深，往里走都可以重复这三步，**操作拥有区域，区域容纳块，块排列操作**。往外走也一样。从加法所在的块先找到区域，再找到拥有区域的操作，就知道这一次是在函数体内，还是在某个分支里。

为什么既要有区域又要有块？看[同一文件里的两个函数](../../../../../examples/mlir/ir-construction/results/choose.mlir)。`@choose_scf` 的 `scf.if` 有两个区域，分别表示真侧和假侧，`scf.if` 规定一次选择进入哪一侧。`@choose_increment` 用跳转表达同一个选择，函数体只有一个区域，里面有入口、真侧、假侧和汇合四个块。跳转给出这些块之间的控制流。**区域让操作能给不同的程序片段规定各自的角色。块为一组操作提供顺序、入口和可接收的参数。** 有几条路径不能靠数区域或数块来判断。

在 C++ 里，`mod->walk` 递归遍历包含在模块里的操作。把回调参数写成 `arith::AddIOp`，遍历时就只对整数加法调用这段代码。下面是[查询程序](../../../../../examples/mlir/ir-construction/src/inspect.cpp)的骨架。

```cpp
mod->walk([](arith::AddIOp add) {
  auto fn = add->getParentOfType<func::FuncOp>();
  if (!fn)
    return;
  for (OpOperand &slot : add->getOpOperands())
    showSource(slot);
});
```

`getParentOfType` 沿包含关系向外查找最近的函数。即使没有给 `%cond` 传入任何实参，遍历也会访问真侧的加法。稍后调用用户函数，条件为假时这条加法一次也不执行。

## 从操作数找到结果或块参数 {#沿输入位置找到定义}

再看图里的箭头。现在停在加法上，沿着两个输入位置分别往回找。位置从 0 算起。

| 加法的输入 | 引用哪个值 | 走到哪里停下 |
|---|---|---|
| 第 0 个 | `%x` | 入口块的参数 0 |
| 第 1 个 | `%one` | `arith.constant` 的结果 0 |

到这里已经遇到了 MLIR 中值（`Value`）的两种来源。**块参数**叫 `BlockArgument`，**操作结果**叫 `OpResult`。每个值都有类型。给定一个值，还能唯一确定它是哪一个块的第几个参数，或是哪一条操作的第几个结果。这是静态单赋值（SSA）在对象里的体现。

这里的“第几个”只在所属的块或操作里有意义。`%one` 和 `%y` 都是结果 0，类型也都是 `i32`。即使某次执行恰好传入 0，两个结果都是整数 1，它们仍是两个 SSA 值。前者由常量操作定义，后者由加法定义。反过来，传入 10、20 两次，入口仍只有一个块参数 `%x`，运行时它先后接收不同的数。

查 `%one`，能回到常量操作，再从里面读出整数 1。查 `%x`，我们已经到了函数入口。想知道这一次它到底是 10 还是 20，还需要看具体调用。入口参数也有定义，只是找不到一条产生它的操作。C++ 里对块参数调用 `getDefiningOp()` 会得到空指针。

加法本身又定义了一个值 `%y`。返回操作把它放进自己的第 0 个输入位置。现在假设将 `return %y` 改成 `return %x`。三条操作仍按原顺序放在同一个块里。图中需要改的是通往 `func.return` 的那一根箭头。**程序可以保持完全一样的包含结构，却算出不同的结果。**

## 同一个值用两次，算几个使用者 {#一个值用两次}

来看第二个函数。这里故意让两个输入位置引用同一个值。

<!-- mlir-example: ssa-two-uses -->
```text
module {
  func.func @double(%x: i32) -> i32 {
    %y = arith.addi %x, %x : i32
    return %y : i32
  }
}
```

假如想把第二个 `%x` 换成常量 1，必须能指出要改的是哪一处。MLIR 为每个操作数位置保留一个 `OpOperand` 对象。它知道自己属于哪条操作、排在第几位、目前引用哪个 `Value`。

```text
入口块参数 %x    ←    加法的输入位置 0
                ←    加法的输入位置 1
```

这张小图特意从使用处指向定义，查的是来源。沿箭头去查，两个位置得到相同的 `Value`。沿相反方向，从 `%x` 去找哪里在用它，会得到两处**使用**（use）。使用这个值的操作（user）只有一条。以后要改写 IR，替换一个输入位置和替换某个值的全部使用显然会做不同的事。

回到遍历中的 `showSource`。参数 `slot` 指定一个输入位置，`slot.get()` 取回这个位置引用的值。

```cpp
static void showSource(
    OpOperand &slot) {
  auto &out = llvm::outs();
  Value v = slot.get();
  if (auto arg =
          dyn_cast<BlockArgument>(v))
    out << "block argument "
        << arg.getArgNumber();
  else
    out << v.getDefiningOp()->getName()
        << " result "
        << cast<OpResult>(v)
               .getResultNumber();
}
```

`dyn_cast` 试着把值当成块参数来看。成功就直接读出参数编号。失败就只剩操作结果这一种可能，可以放心地去取定义它的操作和结果编号。对于 `@add_one` 的第二个输入，这段代码会走到 `else`，打印 `arith.constant result 0`。换到 `@double` 的同一位置，再看[实际输出](../../../../../examples/mlir/ir-construction/results/slots.txt)。

```text
@double  arith.addi
  operand 0 <- block argument 0
  operand 1 <- block argument 0
  argument 0: uses=2 users=2 distinct=1
```

中间的 `users=2` 容易出乎意料。`getUses()` 逐项给出两个 `OpOperand`。`getUsers()` 沿同一批使用给出各自所属的操作，因而把同一条加法给了两次。按操作身份去重，才得到 `distinct=1`。看到一个 API 返回“使用者”，还得看它遍历的是哪些记录。

## 从一个定义找到全部使用点

假设只有从输入位置到值的指针。查一条加法的右输入很快。要反查谁用了 `%x`，却得重新遍历函数里的每个操作，检查每一个输入。若接下来还要查 `%one`、`%y`，又要重复相同的工作。

MLIR 把每一次使用本身串成了一条链。`Value` 是个轻量的 C++ 句柄，背后的[值对象](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Value.h#L36-L52)保存使用链的入口。属于加法的两个 `OpOperand` 既各自记下“我读的是 `%x`”，又分别充当这条链上的一个节点。`getOwner()` 可以从节点回到加法。

```text
按槽查询      add[0] ──→ x     add[1] ──→ x

按值反查      x.firstUse ──→ add[1] ──→ add[0] ──→ 空
```

下面一行只示意一种可能的链表顺序。`add[1]` 与上面一行的 `add[1]` 是同一个位置。现在就能看懂[使用链的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/UseDefLists.h#L242-L273)为什么可以很快回答两个问题。链首为空，值就没有使用者。链首存在而且没有下一个节点，`hasOneUse()` 才返回真。`@double` 的参数不满足后一个条件。若要知道使用总数，要把整条链走完。链的先后也不能用来推断程序的执行次序。

再设想把右输入换成已经存在的常量结果。`add[1]` 需要从 `%x` 的使用链上摘下来，记下新的值，再接入常量结果的使用链。这正是 [`set` 的三步](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/UseDefLists.h#L155-L169)。两个值的使用次数随之变化。至于换完以后程序是否仍然正确，这三步完全没有检查。

## 在条件分支里定位加一操作 {#回到那条加法}

现在可以完成最初的查询。对每条整数加法逐槽检查，下面是其中的判断，`v` 来自 `slot.get()`。

```cpp
if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
  auto integer = dyn_cast<IntegerAttr>(c.getValue());
  if (integer && v.getType().isSignlessInteger(32) && integer.getInt() == 1)
    out << " [i32 one]";
}
```

`getDefiningOp<arith::ConstantOp>` 同时问了两件事。这个值有没有定义它的操作？有的话，那是不是算术方言的常量？通过后再看操作里记下的**属性**，这里要求它是一个整数，产生的值具有 `i32` 类型，整数内容为 1。`@add_one` 的第 1 个槽得到标记。调换左右输入，标记移到第 0 个槽。把常量改成 2，保留 `%one` 的拼写，标记消失。若另一个操作恰巧也能算出 1，这次查询不会推导它的结果。

用[实验手册](../../../../../examples/mlir/ir-construction/README.md)中的 `inspect` 分别读 `inputs/objects.mlir` 和 `results/choose.mlir`。在[第二份输出](../../../../../examples/mlir/ir-construction/results/choose-slots.txt)中看 `@choose_scf`。

```text
@choose_scf  arith.addi
  operand 0 <- block argument 1
  operand 1 <- arith.constant result 0 [i32 one]
  argument 0: uses=1 users=1 distinct=1
  argument 1: uses=2 users=2 distinct=2
```

为什么这次第一个输入来自参数 1？因为函数先接收条件，再接收 x。还可以用这份结果检查自己有没有漏看一条引用。加法只读一次 x，x 的使用数却是 2。回到假侧的 `scf.yield %x`，第二处就在这里。`@double` 也有两处使用，但它们属于同一条加法。调用 `@double` 时两个槽都读 x。调用 `@choose_scf` 时，两处使用只能执行其中一处。

这几份输出里用序号就能讲清参数的来源。到了[有多个块的函数](./values-ssa.md)，两个不同的块都可以有参数 0。碰到相同的序号，还得用 `BlockArgument::getOwner()` 查所属块，或直接比较两个 `Value`。

## 通用打印格式里多了什么 {#为什么打印出来变了样}

在 `examples/mlir/ir-construction` 目录把[这两个函数](../../../../../examples/mlir/ir-construction/inputs/objects.mlir)交给 `mlir-opt`，让它用通用格式打印，再读回来。

```sh
mkdir -p runs
mlir-opt inputs/objects.mlir \
  --mlir-print-op-generic > runs/generic.mlir
mlir-opt runs/generic.mlir
```

这次和第一章展开 `scf.if` 有一个关键区别。第一章改变了程序内部的结构，这里只改变把它写在纸上的方式。平常看到的 `func.func @add_one(...)` 是函数方言提供的简洁语法。通用写法把操作名放在双引号里，把操作数、静态信息、区域和类型分别写出来。下面只留第一个函数，给值取回原来的名字，省去加法的默认属性。[完整输出](../../../../../examples/mlir/ir-construction/results/objects-generic.mlir)里可以看到它们。

<!-- mlir-example: ir-model-2 -->
```text
"builtin.module"() ({
  "func.func"() <{
    function_type = (i32) -> i32,
    sym_name = "add_one"
  }> ({
  ^bb0(%x: i32):
    %one = "arith.constant"()
      <{value = 1 : i32}> : () -> i32
    %y = "arith.addi"(%x, %one)
      : (i32, i32) -> i32
    "func.return"(%y) : (i32) -> ()
  }) : () -> ()
}) : () -> ()
```

先读 `^bb0(%x: i32)`，入口块和参数现在都露出来了。再看加法，括号里的两个操作数与冒号后面的两个输入类型逐项相配，箭头右边是它产生的结果类型。

这里有两处容易混淆的箭头。

- `function_type = (i32) -> i32` 说明将来**调用** `@add_one` 要交一个整数，能拿回一个整数。
- 结束函数体的 `}) : () -> ()` 描述的是模块里这一项**定义**。把函数定义放进模块不会当场给它一个整数，也不会当场算出加一的结果。

可以把它同实际调用位置并排看。

<!-- mlir-example: ir-model-3 -->
```text
module {
  func.func @callee(%x: i32) -> i32 {
    %one = arith.constant 1 : i32
    %y = arith.addi %x, %one : i32
    return %y : i32
  }
  func.func @caller(%input: i32) -> i32 {
    %output = func.call @callee(%input)
      : (i32) -> i32
    return %output : i32
  }
}
```

在 `@caller` 里，`%input` 参与本函数的值传递，`@callee` 则用**符号名**指向另一项定义。若在函数体里再写一条相同的调用，就会多一条操作和一个新的结果，两处仍共用同一项函数定义。若只是把 `@caller` 运行两次，IR 中的调用操作不会增加。后面讲[符号与作用域](./symbols.md)时会继续追这条关系。

## 矩阵乘加内部的块参数从哪里来 {#乘加的区域}

再读一次[第一章的分块程序](../../../../../examples/mlir/ir-construction/results/tiled.mlir)。能看到乘二用的 `arith.muli`，却看不到累加用的 `arith.addi`。试着只换打印格式。

```sh
mlir-opt results/tiled.mlir --mlir-print-op-generic
```

这里用 `mlir-opt`。前面的 `inspect` 只加载了函数、算术和两种控制流方言，无法读入这个文件里的张量和线性代数操作。在通用格式中搜 `"linalg.matmul"`，它也有一个区域。下面省去了属性和外层类型，保留实际的值编号。

```text
%15 = "linalg.matmul"(%12, %13, %14) … ({
^bb0(%arg8: i32, %arg9: i32, %arg10: i32):
  %20 = "arith.muli"(%arg8, %arg9) …
  %21 = "arith.addi"(%arg10, %20) …
  "linalg.yield"(%21) : (i32) -> ()
}) …
```

用刚学的办法查加法。右输入来自乘法的结果 0。左输入是这个块的参数 2。再调 `getDefiningOp()` 就停下来了。那它到底是不是第一章的初值 5？

按 `linalg.matmul` 的计算规则，前两个参数接收本次要乘的两个数，第三个参数接收**当前累加值**。以 `P[2,3]` 为例，按 k 递增的次序手算。第一次传入 5，与 15 相加得到 20。第二次传入 20，与 −24 相加得到 −4。四次传入第三个参数的数依次为 5、20、−4、−4，最后交出 28。只看 `%arg10` 的使用链，既不会看到四个不同的定义，也找不到直接连到常量 5 的输入槽。要找到最初的 5，得回到外层矩阵乘加的第三个操作数 `%14`，从初值切片继续查到 `linalg.fill`。

换成通用格式以后，打印器把原先省略的区域也写了出来。矩阵乘法仍在原位，我们却可以同时看见一整块矩阵乘法和一次标量更新。**包含关系能带我们找到更新式，定义与使用关系能说明它引用了谁。块参数每次接收什么，还要看拥有区域的操作如何使用它。**

## 重新解析后，哪些对象仍然相等 {#对象身份}

用 `inspect` 查询[原文件](../../../../../examples/mlir/ir-construction/inputs/objects.mlir)、[通用形式](../../../../../examples/mlir/ir-construction/results/objects-generic.mlir)和[重新打印的文件](../../../../../examples/mlir/ir-construction/results/objects-printed.mlir)，三次输出完全相同。假设编译器把第一次查询得到的使用次数存进了一张表，以 `@add_one` 的入口参数为键，记录的次数为 1。重新读入程序之后，用新函数里对应的 `Value` 能查到原来那一项吗？

先要区分打印和重新解析。打印时，内存里原有的模块还在，打印器给里面的值取了能在文本里分辨的名字。重新解析时，解析器看到一项函数定义，就要创建一个函数，连同它的区域、入口块和参数。看到某处又写了 `%arg0`，它要在**本次解析得到的定义**中找到对应项。文本里没有指向上次解析所得对象的指针。

[identity.cpp](../../../../../examples/mlir/ir-construction/src/identity.cpp) 让三份模块在同一进程中同时存在。第一份从 `objects.mlir` 读入，另两份都由它打印出的通用格式解析得到。两次重读有一个区别。第一次仍用原来的 `MLIRContext`，第二次新建一个上下文。**上下文为一批 IR 提供共用的方言定义以及类型、属性等对象的存储。** 同一个上下文中可以有多个独立模块。

```cpp
auto local = parseSourceString<ModuleOp>(text, &ctx);
auto remote = parseSourceString<ModuleOp>(text, &other);
```

在三个模块里分别按符号名找到 `@add_one`。再加一组对照，只复制原函数的 C++ 句柄 `auto handle = fn;`。运行 `runs/build/identity inputs/objects.mlir`，把每一份和原函数对比，得到[下面的结果](../../../../../examples/mlir/ir-construction/results/identity.txt)。列名中的参数指入口参数 0。

| 取得方式 | 同一上下文 | 参数类型相等 | 同一函数操作 | 同一参数 |
|---|---|---|---|---|
| 复制句柄 | 是 | 是 | 是 | 是 |
| 原上下文重读 | 是 | 是 | 否 | 否 |
| 新上下文重读 | 否 | 否 | 否 | 否 |

最值得解释的是中间一行。`x.getType() == other.getType()` 得到真，`x == other` 却得到假。两种比较在底层都比较句柄指向的对象，差别在于对象是怎样产生的。

- **类型。** 同一上下文会让相同的整数类型共享一份存储，这称为唯一化。创建整数类型时，位宽和符号约定决定要取哪一种。LLVM 20.1.8 甚至为这里用的不带符号约定的 32 位整数 `i32` [预留了一个缓存项](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/MLIRContext.cpp#L1053-L1084)。两个参数索取同一种类型，都拿到它。所以[类型比较](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Types.h#L87-L96)只需比较存储身份。
- **值。** 两个入口块各自定义自己的参数。同样的类型、同样的参数序号，仍然需要两个[值对象](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Value.h#L117-L134)。否则在一份模块里给参数接上一个新使用者，另一份模块的使用链也会平白多出一项。现在就能回答开头的问题，旧表中的 `Value` 键匹配不到重读后的参数。

换到新上下文，连类型存储都各有一份。双方仍然都能回答“这是不带符号约定的 32 位整数吗”，`isSignlessInteger(32)` 对二者都成立。跨上下文比较原始类型句柄，问的却是是否共用一份存储。需要在另一上下文构造程序时，像本次解析器所做的那样，在目的上下文中重新取得类型。

## 怎样检查两份函数的结构对应 {#结构对应}

对象全换过，仍然可以沿定义建立对应关系。在纸上把两个 `@add_one` 并排写下，用 `x′` 表示右侧的参数。忽略文件名和行列号，先检查函数名与签名，然后同步走过两边的入口块。

| 读到哪里 | 到这一步需要核对什么 | 通过后记下 |
|---|---|---|
| 入口 | 第 0 个参数的类型相同 | `x ↔ x′` |
| 常量 | 都是 `i32` 常量 1 | `one ↔ one′` |
| 加法 | 运算、标志和结果类型一致，输入都能按已有配对找到 | `y ↔ y′` |
| 返回 | 左边交出 y，右边是否交出与它配对的值 | 无新结果 |

为了检验最后一步，保持这三条操作和它们的次序不变，只把右侧改成 `return %x`。两边都返回 `i32`。两边的加法也都还在。可是左侧返回操作的输入是 y，沿表去找应该得到 y′，实际读到的却是 x′。**最早暴露差别的地方是返回操作的输入。**

工程在同一个上下文中把手写函数分别与同一个[构造器](./building-ir.md)的两份输出比较。用 `OperationEquivalence::isEquivalentTo`，指定 `IgnoreLocations`，因为一份程序读自手写文件，另一份读自构造器的打印结果。对[正常函数](../../../../../examples/mlir/ir-construction/results/add.mlir)得到 `structure=1`，对[返回 x 的版本](../../../../../examples/mlir/ir-construction/results/return-x.mlir)得到 `structure=0`。这次只比较两个同名函数，手写模块里另外那项 `@double` 不参与。

再取本章查询常量时用过的变体。保留 `return %y`，只交换另一份函数里加法的左右输入。按表从左到右配对，第一个槽预期读 x′，实际读到 one′。这一次，同一个工具也给出 `structure=0`。可是 `x + 1` 和 `1 + x` 对这里的整数加法总给出相同结果。前一种不匹配暴露了错译，后一种不匹配只说明当前比较方法没有认出相同的计算。

<details>
<summary>既然整数加法满足交换律，为什么 MLIR 20.1.8 在这里判为不匹配？</summary>

本例调用的[整函数比较](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L886-L902)提供了一个专门比较可交换操作数的回调。然而进入函数体后，[区域比较递归检查内部操作](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L734-L741)。请对照[从操作进入区域的这次调用](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L876-L881)，它传下了定义的配对方法，却没有把交换匹配回调继续传进去。比较到函数里的 `arith.addi` 时，走的是[按位置逐个对照的分支](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L845-L864)。这里的结论只针对这版工具、这个入口和这两份函数。

</details>

第一章把 `scf.if` 展开为跳转后，连块的数量都变了。要说明那两份函数交出相同的数，得回到沿路径传值的论证。

到现在为止，我们从模块走到操作，从输入位置走到定义，再从两份函数的定义配对检查程序。下一章把方向反过来。给定一条加法，先建起它需要的块和输入，在内存里造出一份能和手写函数逐项对上的程序。

[下一章 · 用 OpBuilder 构造第一个 MLIR 函数](./building-ir.md)　[对象遍历指南](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/)　[类型与属性的存储](https://mlir.llvm.org/docs/DefiningDialects/AttributesAndTypes/)　[第 9 章 · SSA 使用链与操作数替换](../rewriting/uses.md)
<style scoped>
.ir-pair {display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin:1.2rem auto}
.ir-pair>div {flex:1 1 269px;max-width:320px;min-width:0;overflow:hidden}
.ir-pair img {width:200%;max-width:none}
.ir-pair>div+div img {transform:translateX(-50%)}
</style>
