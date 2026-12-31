---
description: 用 C++ 构造加一函数，再移动一条仍有两处使用的加法。追踪插入点、所有权和验证失败的位置。
keywords: MLIRContext、OwningOpRef、Attribute、FunctionType、OperationState、Insertion Point、InsertionGuard、插入点、对象寿命、所有权、remove、erase、终结操作、支配、verify
title: 用 OpBuilder 构造第一个 MLIR 函数
updated: 2027-01-01
pageClass: compact-tables mlir-intro
---

<script setup>
import PlacementView from './PlacementView.vue'
</script>

# 用 OpBuilder 构造第一个 MLIR 函数

<span id="从类型到第一次构造"></span>

```text
fn add_one(x: i32) -> i32 {
  var y: i32 = x + 1
  return y
}
```

上一章从加法出发，沿输入找到了块参数 x 和常量结果。自己写生成器，先后次序刚好反过来。得先让这两个定义存在，才有东西可以交给加法。还得决定谁来保存这条加法，让接下来生成的返回操作有权使用它的结果。

这次用 C++ 直接建立[上一章](./ir-model.md)读过的对象。我们已经知道这几行源码的意思，先用手写的构造步骤代替前端。`x` 对应函数入口参数，`y` 此后没有再赋值，可以直接用加法结果表示。只考虑加一不会溢出的输入。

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

先给自己一个构造顺序。沿**包含关系**从外向内，建模块、函数和入口块。沿**定义与使用关系**从前往后，建参数与常量、加法、返回。代码节选自同一份可编译的 [build.cpp](../../../../../examples/mlir/ir-construction/src/build.cpp)，使用 LLVM/MLIR 20.1.8。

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

第一行给构造器新建了一个上下文 `ctx`。上一章的查询程序也有自己的上下文。两个程序之间传递的是打印出的 IR 文本，各自在自己的上下文中取得类型和属性。

C++ 编译器看过头文件，就能识别名字 `arith::AddIOp`。构造程序运行时，还需要在当前上下文里找到这类操作的注册信息。这里用 `loadDialect` 显式载入函数和算术两个方言。内置方言已由上下文载入，所以没有单独载入 `builtin` 的步骤。

`OpBuilder` 是我们接下来用的构造工具。`at` 则是自己写的简短辅助函数，将行号、列号连同文件名记成一个位置。它不会打开文件，更不会解析源码。

```cpp
OwningOpRef<ModuleOp> mod =
    ModuleOp::create(at(1, 1));
b.setInsertionPointToEnd(mod->getBody());
```

这个模块是整棵 IR 的根，没有外层块替我们保管它。`OwningOpRef<ModuleOp>` 负责在离开作用域时[销毁它一直持有的模块](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/OwningOpRef.h#L20-L51)。操作里会用到上下文中的类型、属性和位置，所以先声明 `ctx`，再声明 `mod`。C++ 在退出时按相反次序析构局部对象，模块先销毁，上下文最后销毁。

模块创建时已经带着一个空的主体块。第二行把构造器的**插入点**放在该块末尾。插入点含有两项信息，目标块和块内的一个位置。位置可以在一条已有操作之前，也可以是块末尾。接下来通过 `b.create` 新建的操作就会插到这里。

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

对照这三个时刻就能看出，函数类型里有一个输入，和程序里已经能读到一个输入是两件事。

| 执行完哪一步 | 函数签名 | 函数体 | 可以交给加法的 `x` |
|---|---|---|---|
| `getFunctionType` | 在上下文中取得类型 | 还没有函数 | 无 |
| `create<func::FuncOp>` | 已写进函数 | 有区域，尚无块 | 无 |
| `fn.addEntryBlock()` | 不变 | 有入口块 | 入口参数 0 |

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

整数属性（Attribute）把“具体是几”记在常量操作里。加法的两个输入位置都要求引用值（Value），所以传给加法的是 `x` 和 `one`。`b.create<arith::ConstantOp>` 返回操作的类型化句柄，这里用它初始化 `Value`，取的就是它唯一的结果。对加法我们把取得操作和取得结果写成了两步。

如果拿同一个 `attr` 再 `create` 一次，两条常量操作可以共享属性，但各自都有结果 0，各自维护一条使用链。在判断一处加法是否直接使用常量 1 时，两者都合格。要查“我刚才建立的那条常量还有谁在用”，就只能查其中一个结果。这是上一章对象身份问题在构造器里的具体后果。

## 一次 create 怎样把操作放入块中 {#一次创建}

调用 `b.create<arith::AddIOp>(at(2, 18), x, one)` 时，我们既没有告诉它加法的全名，也没有传结果类型。构造器怎么知道要建立怎样的对象？

顺着这一版 [`OpBuilder::create` 的模板](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Builders.h#L484-L512)往下读，可以把这一次调用展开成下面几步。这里用具体操作名替换了模板参数，略去检查细节。

```text
建立 OperationState     操作名 arith.addi，位置 add.toy 第 2 行第 18 列
AddIOp::build            填入 x 和 one，设溢出标志，确定一个 i32 结果
Operation::create        按上述记录创建操作、结果和输入槽
OpBuilder::insert        按当前插入点放入入口块
```

`OperationState` 是创建前收集的信息。`arith.addi` 要求[两个输入和结果类型相同](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L32-L37)。**假定输入合法，知道第一个输入的类型，就能唯一确定结果类型。** 在这版生成的 `ArithOps.cpp.inc` 中，`AddIOp::inferReturnTypes` 正是取 `operands[0].getType()` 作为唯一的结果类型。

这一步用到了一个前提，却没有证明它。用 `build --mixed-width` 让 x 仍为 `i32`，只把常量换成 `i64`。在[运行记录](../../../../../examples/mlir/ir-construction/results/diagnostics.txt)的末尾，可以看到创建操作与检查程序分别得出了什么。

```text
before verify: i32, i64 -> i32
… 'arith.addi' op requires the same type for all operands and results
```

`create` 已经给出了 `i32` 的结果，随后 `verify` 才指出两个输入并不同型。另一些操作可能要求调用者显式提供结果类型。两种情况下，[通用构造路径](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Builders.cpp#L417-L455)都可以接收填好的记录，建立操作，再把它插入指定的块。以后[定义新方言](../dialect/clamp.md)时，还要自己决定哪些信息足以推出结果类型，哪些前提必须另外检查。

把创建和插入分开看，有一个直接的用处。**操作引用哪些值，由创建时写入的操作数决定。操作位于哪个块，由插入位置决定。** 插入点不会自动跟着输入值移动。甚至在没有设置插入点时，这条通用路径也能创建对象，只是没有块接收它。此时调用者得负责后续安置和释放。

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

创建加法后短暂处于这种状态很正常。只要在把整份程序交出去之前补上返回，验证就能通过。至于返回的究竟是不是源程序要求的那个值，还要另行判断。

## 返回了错误的值，为什么还能通过验证 {#返回值与验证}

把生成返回的那一步改成 `b.create<func::ReturnOp>(at(3, 3), x)`。从源程序看，加法算出来的 y 还在，调用者却永远拿不到它。用 `build --return-x` 可以重现这次改动。

站在验证器的角度，函数声明返回一个 `i32`。入口参数 x 从进入块起就可用，它也有这个类型。`func.return` 的操作数个数、类型和使用位置都合法。`arith.addi` 的结果从此无人使用，这一点本身并不违反 IR 规则。

将两份生成物分别与[手写的参考函数](../../../../../examples/mlir/ir-construction/inputs/objects.mlir)比较，再将它们编译为机器码并实际调用。再加上前一章交换左右输入的手写变体，就能把[结构比较](../../../../../examples/mlir/ir-construction/results/identity.txt)和[调用记录](../../../../../examples/mlir/ir-construction/results/calls.txt)放在一起读。

| 生成或改动的程序 | IR 验证 | 工具判定结构对应 | 输入 10 时 |
|---|---|---|---|
| 不生成返回 | 拒绝 | 未比较 | 不执行 |
| `y = x + 1`，返回 x | 通过 | 否 | 返回 10 |
| `y = 1 + x`，返回 y | 通过 | 否 | 返回 11 |
| `y = x + 1`，返回 y | 通过 | 是 | 返回 11 |

中间两行都通过了验证，也都没有通过结构比较。传入 10 就足以推翻“返回 x 正确”这个猜想。交换左右输入的版本在这个输入上得到 11，要确认它对其余输入也正确，可以依靠整数加法的交换律。**验证器回答程序是否合法，结构比较帮助定位改动，判断是否正确翻译了源程序还要回到计算的含义。**

## 谁拥有操作，谁还在使用结果 {#移出与插回}

到这里，`@add_one` 已经可以交付。如果要接手一份**已经建好**的函数，再往里面添加计算，情况会复杂一些。

假定新需求是把刚刚算出来的 y 加到它自己身上，返回 $2(x+1)$。我们把这个新版本叫作 `@double_next`。现在只比较**两次加法都在有符号 32 位范围内**的输入。例如 `x = 1073741823` 时，第一次加一仍可表示，第二次相加却达到 $2^{31}$，已经超出范围。

[placement.cpp](../../../../../examples/mlir/ir-construction/src/placement.cpp) 读入构造器打印的模块，找到原来的返回 `ret`，沿它的输入找到 y，再沿 y 找到第一条加法 `first`。程序只对刚才构造的单块函数做这个实验。以下节选略去输入检查。

```cpp
Value y = ret.getOperand(0);
auto first = y.getDefiningOp<arith::AddIOp>();

b.setInsertionPoint(ret);
auto twice = b.create<arith::AddIOp>(ret.getLoc(), y, y);
ret->setOperand(0, twice.getResult());
```

入口块已经有终结操作。若像第一次构造那样写到块末尾，新的加法会落到 `return` 之后。`setInsertionPoint(ret)` 明确指定要插在 `ret` **之前**。加法插进去后，这个位置仍然是 `ret` 之前。它跟着一条具体操作定位，并没有记住“这是块中第 3 行”。

先只执行到新加法创建完成。此时 y 有几处使用？原来的 `return` 还读它，新加法又有两个槽读它，所以答案是三处。执行 `setOperand` 后，返回改读第二条加法的结果，y 只剩两处使用。两条加法都没挪位置，使用链已经变了。

接着做相反的实验。保持所有输入槽不变，暂时把第一条加法从块中取出。下图省去了类型和方言前缀。选到第 4 步时，先看块内还有哪些操作，再看标出下划线的两个输入。

<PlacementView />

在第 4 步，`first->remove()` 已经执行。`first->getBlock()` 返回空指针，沿块里的操作列表再也找不到第一条加法。可是 `y.getDefiningOp()` 仍能找到它，沿 `y.getUses()` 还能看见两个位置。程序里这两个事实可以同时成立。

要解释它们，需要分清三种关系。

- **所有权。** 最外层的 `mod` 管理模块。模块通过区域和块拥有函数，函数又通过其区域和入口块拥有两条加法。移出第一条加法后，块不再负责销毁它。本例的编辑代码接手这项责任，两条路径都要把它插回一次。
- **借用。** `first`、`Operation *` 和 `Value y` 让 C++ 代码能访问已有对象。复制这些句柄不会复制对象，也不会延长对象的寿命。
- **使用。** 第二条加法中的 `OpOperand` 仍然引用 y。它们记录的是程序的数据依赖。它们没有接手第一条加法的所有权，也不能替它在块中安排合法位置。

[`remove` 和 `erase`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Operation.cpp#L537-L550) 的区别正在这里。前者把操作从块中移出，对象仍然存活。后者会销毁操作及其结果。在这里直接 `erase` 会让第二条加法失去定义。若将来决定删除第一条加法，要先处理仍在使用结果的位置，再判断删除计算是否会改变程序可观察的行为。销毁后也不得继续用先前的 `first` 或 y 访问它。[第 9 章](../rewriting/uses.md)会在一次真正的优化中处理这些条件。

## 恢复插入点以后，定义还支配使用吗 {#插入点恢复}

刚才移出的加法要插回哪里？有两个候选，都在入口块中，也都在终结操作前。一个在 `twice` 前，一个在 `ret` 前。把图切到 5a 和 5b，可以看到两边的 y 都有两处使用。

```cpp
// 进入这一段之前，插入点在 ret 前。
{
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(twice);
  first->remove();
  if (!late)
    b.insert(first);
}
if (late)
  b.insert(first);
```

[`InsertionGuard`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Builders.h#L325-L355) 在构造时保存插入点，在离开花括号时恢复它。这里保存的是入口块以及指向 `ret` 的位置。整个过程中 `ret` 一直留在块里，这使得保存的位置仍然有效。守卫不会为我们保住一条已经删除的操作，也不会撤销在花括号里做过的修改。

**及时插回。** 在花括号里，插入点还在 `twice` 之前。第一条加法放回去以后，执行顺序是先算 y，再算 `y+y`，最后返回。恢复插入点只影响下一次插入，放好的操作不会跟着移动。[这份 IR](../../../../../examples/mlir/ir-construction/results/placement.mlir)通过验证，传入 10 得到 22。

**延后插回。** 离开花括号时，第一条加法还在块外。守卫已将插入点恢复到 `ret` 之前。这时才插入，得到的顺序是

```text
定义常量 1
z = y + y        ← 此处要读 y
y = x + 1        ← 到这里才定义 y
return z
```

尽管编译器手里的指针能从 z 的两个输入准确找到 y，用户函数执行到 z 时却没有可读的 y。在这样的函数体中，沿任何能到达使用处的路径，都应先经过定义。这称为**定义支配使用**。在本例的单个直线块里，只需检查定义排在使用之前。[验证器的诊断](../../../../../examples/mlir/ir-construction/results/late.txt)是 `operand #0 does not dominate this use`。它首先遇到了新加法的第 0 个输入。两个输入其实都有这个问题。

诊断指向 `add.mlir` 中原来写返回的位置。那是因为创建新加法时我们把 `ret.getLoc()` 传给了它。插入点、源码位置和数据依赖各自有来源。只有把它们分开，才能从这条诊断追到真正出错的构造步骤。

## 编译构造器，验证生成的函数 {#亲手造出这个函数}

在[随文工程](../../../../../examples/mlir/ir-construction/README.md)的 `examples/mlir/ir-construction` 目录下，将 `LLVM` 指向带头文件、库和 CMake 配置的 LLVM/MLIR 20.1.8 构建或安装目录。先构造，再用前一章的工具从文件读回来。

```sh
cmake -S . -B runs/build -G Ninja \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build runs/build -j2 --target build identity placement inspect
runs/build/build > runs/add.mlir
runs/build/build --locations
runs/build/identity inputs/objects.mlir runs/add.mlir
runs/build/placement runs/add.mlir
```

再单独运行 `runs/build/build --unfinished` 和 `runs/build/placement runs/add.mlir --late`。两条命令都应失败。前者缺少一个操作，后者一个也不少。可以对照[带位置的输出](../../../../../examples/mlir/ir-construction/results/locations.mlir)以及[验证器报告使用位置的代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Verifier.cpp#L325-L342)辨认两条诊断各指向什么。

最后试着在自己的副本里直接生成 `return x + x`，只用入口参数构造两个输入，不再建立常量。可以先在纸上预测 `inspect` 会打印几处使用、几个不同的使用者，再编译查询工具核对。

下一章把加法放回 `if`。在同一个块里，定义写在使用之前就解决了刚才的支配问题。分支出现后，即使文本里加法写在返回之前，也可能有一条路绕过它。此时出口该读哪个定义？

[下一章 · SSA 与块参数](./values-ssa.md)　[入口块构造](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/FunctionInterfaces.td#L200-L213)　[第 60 章 · 从 C++ 到 C API，谁拥有这段 IR](../tools/ownership.md)
