---
description: 从函数签名建起入口块，在 C++ 里写下加法和返回。
keywords: Attribute、FunctionType、Insertion Point、终结操作、verify
title: 用 OpBuilder 构造第一个 MLIR 函数
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

# 用 OpBuilder 构造第一个 MLIR 函数

<span id="从类型到第一次构造"></span>

```text
fn add_one(x: i32) -> i32 {
  var y: i32 = x + 1
  return y
}
```

给人讲这段程序时，先说“给 x 加一”就够了。动手生成 IR 却会立即遇到两个很具体的问题。加法需要一个可以引用的 x，它在哪里产生？写好加法以后，下一条操作该放在哪个块里？

这次用 C++ 直接建立[上一章](./ir-model.md)读过的对象。我们已经知道这三行源码的意思，先用手写的构造步骤代替前端。`x` 对应函数入口参数，`y` 此后没有再赋值，可以直接用加法结果表示。只考虑加一不会溢出的输入。

先看构造器实际打印出来的[完整结果](../../../../../examples/mlir/ir-construction/results/add.mlir)。

<!-- mlir-example: built-add -->
```text
module {
  func.func @add_one(%arg0: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg0, %c1_i32 : i32
    return %0 : i32
  }
}
```

接下来每一次创建都可以在这里找到落点。代码节选自同一份可编译的 [build.cpp](../../../../../examples/mlir/ir-construction/src/build.cpp)，沿用 LLVM 20.1.8 的接口。

## 在 MLIRContext 中创建模块 {#先准备一个放函数的地方}

```cpp
MLIRContext ctx;
ctx.loadDialect<func::FuncDialect,
                arith::ArithDialect>();
OpBuilder b(&ctx);
auto at = [&](unsigned line,
              unsigned col) {
  return FileLineColLoc::get(
      &ctx, "add.toy", line, col);
};
```

`ctx` 提供构造时共用的环境。其中载入了函数和算术这两组操作的定义。后面用到的 `i32` 类型、整数属性和源码位置也都在这个环境中取得。同一上下文中的同一种整数类型可以反复取用，无须自己分配一个 C++ 对象再到处传递。让上下文活到这份 IR 用完为止。

`OpBuilder` 是我们接下来用的构造工具。`at` 则是自己写的简短辅助函数，将行号、列号连同文件名记成一个位置。它不会打开文件，更不会解析源码。

```cpp
OwningOpRef<ModuleOp> mod =
    ModuleOp::create(at(1, 1));
b.setInsertionPointToEnd(mod->getBody());
```

模块创建时已经带着一个空的主体块。`mod` 负责管理这个最外层对象的寿命。第二行把构造器的**插入点**放在该块末尾。可以把插入点看成“哪个块、在块中的什么位置”这对信息。接下来通过 `b.create` 新建的操作就会插到这里。

此时构造器才有地方安放函数。

## 从函数签名到入口块参数 {#根据签名建立入口}

```cpp
auto i32 = b.getI32Type();
auto sig = b.getFunctionType({i32}, {i32});
auto fn = b.create<func::FuncOp>(
    at(1, 1), "add_one", sig);
Block *entry = fn.addEntryBlock();
Value x = entry->getArgument(0);
```

`i32` 是一种没有附带符号约定的 32 位整数类型。这里没有给 `arith.addi` 指定溢出标志，结果按 $2^{32}$ 取模，见[这版整数加法的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L223-L248)。要完整实现小语言的溢出报错，就得另外生成检查。`sig` 里的两个列表依次列出函数接收和交回的类型。现在没有任何一次具体调用，我们也还没有一个整数可以拿来做加法。

第三行创建 `func.func`，放入模块的主体块。`fn` 是能用函数专用接口访问这条操作的句柄。此刻它已经知道名字和签名，函数体的区域里却一个块也没有。

变化发生在 `fn.addEntryBlock()`。它读取签名中**输入**的类型列表，为每一项建立一个对应的块参数。这里只产生一个 `i32` 参数。输出列表不会再替我们生成另一个块参数，稍后得靠返回操作交出结果。

`entry->getArgument(0)` 就这样拿到了 x。在 C++ 里，`Value x` 保存的是一个指向 IR 中该定义的句柄。第一次调用传 10，第二次传 20，构造器都不用改，也不需要再执行一次。

## 移动插入点，把常量写进函数体 {#让整数-1-成为加法的输入}

函数已经有了入口。先停一下，检查当前的插入点。上一次调用 `setInsertionPointToEnd` 指向的是模块的主体块。`fn.addEntryBlock()` 改变了函数里的结构，**构造器还留在函数外面**。

```cpp
b.setInsertionPointToEnd(entry);
auto attr = b.getI32IntegerAttr(1);
Value one = b.create<arith::ConstantOp>(
    at(2, 20), attr);
auto add = b.create<arith::AddIOp>(
    at(2, 18), x, one);
Operation *op = add.getOperation();
Value y = add.getResult();
```

第一行把插入点移进函数。紧接着的两行容易混淆，因为它们都在处理同一个 1。

| C++ 变量 | 它表示什么 | 函数入口块里多了什么 |
|---|---|---|
| `attr` | 编译器可以直接读取的整数属性 `1 : i32` | 暂时没有新操作 |
| `one` | 常量操作产生的 SSA 结果 | `%c1_i32 = arith.constant 1 : i32` |
| `y` | 加法产生的 SSA 结果 | `%0 = arith.addi %arg0, %c1_i32 : i32` |

整数属性（Attribute）把“具体是几”记在常量操作里。加法的两个输入位置都要求引用值（Value），所以传给加法的是 `x` 和 `one`。`b.create<arith::ConstantOp>` 返回操作的类型化句柄，这里用它初始化 `Value`，取的就是它唯一的结果。这里特意把加法的这一步拆开了。

## 从 C++ 操作对象取得加法的 SSA 结果 {#一条加法-三个-c-变量}

```text
          arith::AddIOp add
                  │ getOperation()
                  ▼
x ────────▶ ┌────────────┐
            │  arith.addi │──▶ y
one ──────▶ └────────────┘
             Operation *op
```

`add` 和 `op` 指向同一条加法。知道它是整数加法时，可以直接问 `add.getLhs()` 左边是谁、`add.getRhs()` 右边是谁。写一个能遍历任意操作的工具时，只需拿到 `op`，按位置读 `op->getOperand(0)` 和 `op->getOperand(1)`。切换接口时，入口块里始终只有一条加法。

`y` 则指向图右边的结果。下一条操作需要拿它当输入，回头查定义又能走回同一个 `op`。[构造程序](../../../../../examples/mlir/ir-construction/src/build.cpp)在打印前实际检查了这些对应关系。

```cpp
if (add.getLhs() != op->getOperand(0) ||
    add.getRhs() != op->getOperand(1) ||
    y != op->getResult(0) ||
    y.getDefiningOp() != op)
  return 1;
```

单结果操作让人很容易把操作和结果混为一谈。下面要建的返回操作也有 `Operation *`，但它没有结果。以后遇到一次产生两个结果的操作，两个值都能查回同一个操作，还得靠结果编号才能把它们分开。

从现在的加法回查第二个输入，能沿着 `one` 找到常量操作，再读出 `attr`。这正好走完了上一章开头那次查询的反方向。

## 用 func.return 结束入口块 {#一条返回指令改变了什么}

常量和加法已经能算出 y。函数体到这里还没有说，执行完加法要去哪里。在这个只有一个块的函数里，用 `func.return` 结束该块，把值交给调用者。

```cpp
b.create<func::ReturnOp>(at(3, 3), y);
if (failed(verify(*mod)))
  return 1;
mod->print(llvm::outs());
```

两行都有“返回”的意思，却分属两段程序。第一行让**将来的用户函数**返回 y。第三行让**眼下运行的构造程序**在验证失败时退出并报告错误。这里省去了完整例子里切换诊断模式和打印位置的选项。

此时回看整次构造，只改过两次插入点。

```text
模块的主体块末尾
  写下 func.func

函数的入口块末尾
  写下 arith.constant
  写下 arith.addi
  写下 func.return
```

`create` 负责把一条操作造出来并放进去。在同一个块的末尾连续插入，常量自然排在加法前面。哪一条引用哪一个值，则由传给 `create` 的参数决定。两件事都能在 C++ 里清楚地指出来。

## 漏掉返回，为什么报错在加号上

用配套构造器的 `--unfinished` 选项跳过最后一次创建。`verify` 收到一份停在加法处的模块，输出的[诊断](../../../../../examples/mlir/ir-construction/results/diagnostics.txt)以这句话开始。

```text
loc("add.toy":2:18): error:
  block with no terminator
```

这里把第一条诊断折成两行，省略了后面打印的加法。验证器看到函数入口块最后放的是一条加法。加法没有说明怎样退出这个块，不能充当**终结操作**（terminator）。[这里的检查](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Verifier.cpp#L143-L160)把错误报告在实际存在的最后一条操作上。加法带着我们传入的 `at(2, 18)`，对应[源程序](../../../../../examples/mlir/ir-construction/inputs/add.toy)第二行的加号。缺失的返回指令自己没有位置可供报告。

所以，插入点告诉构造器**下一条写到哪里**，源码位置告诉阅读诊断的人**这条从哪里来**。在同一行里，我们先为第 20 列的 1 建常量，再为第 18 列的加号建加法。两个次序本来就可以不同。

创建加法后短暂处于这种状态很正常。只要在把整份程序交出去之前补上返回，验证就能通过。反过来，即便已经通过验证，把返回值从 `y` 改成 `x` 也未必触犯任何结构或类型规则。此时用 10 调一次，得到 10 就会暴露错误。

## 编译构造器，验证生成的函数 {#亲手造出这个函数}

在 [实验目录](../../../../../examples/mlir/ir-construction/README.md)下，将 `LLVM` 指向带头文件、库和 CMake 配置的 LLVM/MLIR 20.1.8 构建或安装目录。只需编译这一个工具即可试验。

```sh
cmake -S . -B runs/build -G Ninja \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build runs/build --target build
runs/build/build
runs/build/build --locations
runs/build/build --unfinished
```

最后一条预期失败。可以对照[带位置的输出](../../../../../examples/mlir/ir-construction/results/locations.mlir)找出源码第 3 行的返回。接着在自己的副本里，把函数改成 `return x + x`，尝试只用入口参数构造两处输入。打印出的加法应能通过上一章 `@double` 的查询，不再需要任何常量。

下一步恢复 `if`。一旦出现两条路径，生成加法和返回时就得分别回答两个问题。该往哪个块里写？这个块里能引用哪个值？

[下一章 · SSA 与块参数](./values-ssa.md)　[构造器实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Builders.h#L394-L441)　[入口块构造](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/FunctionInterfaces.td#L200-L213)　[类型、属性与 Properties 详解](../../../../notes/compile/mlir/core/types_attributes.md)
