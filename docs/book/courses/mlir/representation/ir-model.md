---
description: 从加法的两个输入位置找到定义，再把程序换种格式打印。
keywords: Operation、Region、Block、Value、OpOperand、OpResult、BlockArgument、use-def
title: MLIR 的对象模型与定义使用关系
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

# MLIR 的对象模型与定义使用关系

<span id="从文本到对象"></span>

假设要给编译器写一个很小的功能，把程序里所有“给一个数加一”的地方标出来。看到下面这行，很容易认出它是一条整数加法。

```text
%y = arith.addi %x, %one : i32
```

可是，光看这一行就能断定它加的是 1 吗？如果 `%one` 是另一个函数传进来的参数，它可能恰好叫这个名字。如果是常量 1，打印出来也可能叫 `%0`。我们得去找第二个输入的**定义**。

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

第一幅图的外框回答“这条加法放在哪里”。函数可以有多个块，块里还可以有带区域的操作。把第一章的循环接到这里，往里找加法仍然只需反复走过**操作拥有区域，区域容纳块，块排列操作**这三步。往外走也一样。从加法所在的块先找到区域，再找到拥有区域的操作，就知道这一次是在函数体内，还是在某个分支里。

## 从操作数找到结果或块参数 {#沿输入位置找到定义}

再看图里的箭头。现在停在加法上，沿着两个输入位置分别往回找。位置从 0 算起。

| 加法的输入 | 引用哪个值 | 走到哪里停下 |
|---|---|---|
| 第 0 个 | `%x` | 入口块的参数 0 |
| 第 1 个 | `%one` | `arith.constant` 的结果 0 |

到这里已经遇到了 MLIR 中值（`Value`）的两种来源。**块参数**叫 `BlockArgument`，**操作结果**叫 `OpResult`。每个值都有类型。给定一个值，还能唯一确定它是哪一个块的第几个参数，或是哪一条操作的第几个结果。这是静态单赋值（SSA）在对象里的体现。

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

把指尖停在第二个输入位置上。在[查询程序](../../../../../examples/mlir/ir-construction/src/inspect.cpp)里，传给这个函数的 `slot` 就是那个位置。`slot.get()` 跨过图里的一根箭头。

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

在 `@caller` 里，`%input` 参与本函数的值传递，`@callee` 则用**符号名**指向另一项定义。第二次调用会多一条调用操作和一个新的结果，两个调用仍可以共用同一项函数定义。模块里的书写次序也没有要求先运行 `@callee` 再运行 `@caller`。后面讲[符号与作用域](./symbols.md)时会继续追这条关系。

再解析打印出来的程序，得到的是新的一批对象，不能拿两次解析的内存地址一一相等当作检查。查看[重新打印的文本](../../../../../examples/mlir/ir-construction/results/objects-printed.mlir)，两个函数的入口参数都叫 `%arg0`，在各自的函数里分别定义。用刚才的查询程序去检查，三份文本里加法的输入来源和使用次数完全相同。这验证了我们关心的那几条关系。还可以把 IR 保存成二进制的 [bytecode](https://mlir.llvm.org/docs/BytecodeFormat/)，换一种传输方式。

## 沿定义查找加一操作 {#回到那条加法}

现在已经能读懂[查询程序](../../../../../examples/mlir/ir-construction/src/inspect.cpp)标出加一的那部分了。遍历函数体找到整数加法，把两个输入都查一遍，因为常量 1 也可能写在左边。对于这里的标量 `i32`，某个输入直接来自值为 1 的 `arith.constant`，就找到了一处目标。在 `@add_one` 上运行，`[i32 one]` 标在第 1 个位置。交换加法的两个输入，它会跟着常量移到第 0 个位置。保留 `%one` 这个名字，只把存的数改成 2，标记就消失了。

若输入来自函数参数，仅靠这次局部查询还不能认定它恒为 1。以后学习程序分析，才会沿调用和路径继续推断。要真正动手替换一处或全部使用，可以看[引用替换和删除](../../../../notes/compile/mlir/compiler/transforms/ir_api.md)。

读程序时从加法倒着找输入。自己构造程序则可以把这个过程反过来，先得到块参数和常量结果，再把这两个值交给新建的加法。

[下一章 · 用 OpBuilder 构造第一个 MLIR 函数](./building-ir.md)　[对象遍历指南](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/)　[Value 与使用的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Value.h)

<style scoped>
.ir-pair {display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin:1.2rem auto}
.ir-pair>div {flex:1 1 269px;max-width:320px;min-width:0;overflow:hidden}
.ir-pair img {width:200%;max-width:none}
.ir-pair>div+div img {transform:translateX(-50%)}
</style>
