---
description: 从两个同名的 x 追到 LLVM 的 φ，再用一次只改变调用记录的错误检验整条路径。
keywords: 差分测试、LLVM IR、调用记录、CF、SCF
title: 从源文件到 CPU，怎样验证编译结果
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

# 从源文件到 CPU，怎样验证编译结果

<span id="从源文件一直走到-cpu"></span>

把两份源文件里的一行并排放好。左边是 [shadow](../../../../../examples/mlir/ir-construction/inputs/shadow.toy)，右边是 [update](../../../../../examples/mlir/ir-construction/inputs/update.toy)。

```text
var x: i32 = x + 1         x = x + 1
```

对输入 `true, 10`，可以在打开编译器之前写下预期。两边的加法都先读形参，随后 `outside(x)` 都记录 11。左边只给内层声明填了初值，函数返回 10。右边写回形参，函数返回 11。

这个独立判断很重要。假设前端把两处写入都绑定给了形参，后面所有生成器都有可能一致地算错 `shadow`。我们先跟踪这行差异，再让机器给出结果。

## 同一棵语法树，怎样对照四种实现 {#四条路从哪一步分开}

在 `blog/examples/mlir/ir-construction` 目录，用[传统编译原理的前端](../../../../../examples/traditional/toycc/frontend/source.py)读入本章的源文件。[这段实验](../../../../../examples/mlir/ir-construction/read_source.py)固定比较 `true, 10`。MLIR 包已带所需的前端和普通图模块，只需 Python 3.9 或更高版本。

```bash
python3 read_source.py shadow tokens
python3 read_source.py shadow ast
python3 read_source.py shadow bound
python3 read_source.py shadow run
python3 read_source.py update run
```

词法器认出 `var`，解析器于是选择声明节点，保留了名字、声明类型和初值。绑定器先检查初值，再为内层 x 引入 2 号。把两棵绑定树在条件内部的部分抽出来看，变动一共有两处。

```text
shadow                      update
write 2                     write 1
  + (read 1) (const 1)        + (read 1) (const 1)
discard                     discard
  outside (read 2)            outside (read 1)

两棵树最后都是 return (read 1)
```

现在可以把树交给四个不同的消费者。图中从同一处并排分开，表示它们共用输入。

```text
源文件 → 记号 → 语法树 → 带编号和类型的树
                         ├─ 树解释器
                         ├─ 普通 CFG → 按块执行
                         ├─ MLIR CF ───────────┐
                         └─ MLIR SCF → MLIR CF ┤
                                               ↓ 各编译一次
                                       LLVM 方言 → LLVM IR
                                               ↓
                                         目标文件 → 本机调用
```

前两条路已经由 `--run` 对照过。第三条直接从树构造带块参数的 MLIR，第四条从树构造区域，再把区域展开。两份 MLIR 都没有先读取第二条路的普通 CFG。它保留的是可反复写入的局部量，正好可以独立检查另外两份实现怎样传递值。

## 从源程序的变量追到 LLVM 的 φ {#在出口寻找那个-1-号}

按[实验说明](../../../../../examples/mlir/ir-construction/README.md)把 `LLVM` 指向 LLVM/MLIR 20.1.8 的构建目录。下面的第一条会构建并运行本单元的整组实验。后面两条可以单独重放生成阶段。

```bash
python3 -B unit.py "$LLVM"
runs/build/from_tree cf < runs/source.json
runs/build/from_tree scf < runs/source.json
```

[脚本的 source_pipeline](../../../../../examples/mlir/ir-construction/unit.py)直接读取三份 `.toy`，把文件生成的节点与手工写出的树对照，包括声明编号、表达式类型、嵌套和行号。随后真正序列化给 C++ 的是**从文件生成的树**。字符范围留在前端，JSON 只把行号传下去。

看 [CF 的输出](../../../../../examples/mlir/ir-construction/results/source-cf.mlir)。`@shadow` 真侧算出的 `%0` 被调用读过之后，出了分支就不再需要它。两条边都不带实参，最后直接返回入口的 `%arg1`。`@update` 的真侧却把 `%0` 送进了汇合块，假侧送来的仍是 `%arg1`。在 [SCF 的输出](../../../../../examples/mlir/ir-construction/results/source-scf.mlir)里，同一个差别表现为 `scf.if` 有没有结果。

继续看[直接生成 CF 这一路的 LLVM IR](../../../../../examples/mlir/ir-construction/results/source-cf.ll)。以下几行来自 `@update`，省去前驱注释。

```llvm
7:
  %8 = phi i32 [ %1, %6 ], [ %4, %3 ]
  ret i32 %8
```

沿假侧的 6 号块过来，`phi` 取形参 `%1`。沿真侧的 3 号块过来，它取加法结果 `%4`。这就是块参数在 LLVM IR 中的对应物。`%4` 和前面的 `%0` 恰好来自同一个加法，不同表示可以各自编号。追踪时要认准加法的输入和它通往哪条边。再查[经过 SCF 的版本](../../../../../examples/mlir/ir-construction/results/source-scf.ll)，多出来的跳转块可能会改变前驱编号。

将这些文件编译成可调用函数还有几步。[run.py](../../../../../examples/mlir/ir-construction/run.py) 插入一个接收两个 32 位整数的入口，先把第一个与零比较，再把得到的 `i1` 传给原函数。这样 Python 端只需按两个 32 位整数的约定调用。之后转到 LLVM 方言，翻译为 LLVM IR，用 `llc` 生成目标文件，最后与[记录调用的 C 代码](../../../../../examples/mlir/ir-construction/src/runtime.c)链接成动态库。每次调用前都先清空日志。

## 返回值相同，调用记录却不同 {#有时返回值完全看不出问题}

第三个源文件 [nested.toy](../../../../../examples/mlir/ir-construction/inputs/nested.toy) 在两条继续的路径上都返回 `outside(7)`。即使传错 x，最后这一步仍然得到 7。于是把调用参数也列在[观察结果](../../../../../examples/mlir/ir-construction/results/source.txt)里。

| 程序 | 输入 | 返回值 | `outside` 依次收到 |
|---|---|---|---|
| `shadow` | `true, 10` | 10 | `[11]` |
| `update` | `true, 10` | 11 | `[11]` |
| `nested` | `true, 10` | 10 | `[10]` |
| `nested` | `true, -1` | 7 | `[0, 7]` |
| `nested` | `false, -1` | 7 | `[-1, 7]` |

最后两行正好区分“执行过加法”和“没有执行加法”。如果把真侧送出的值换回旧 x，两行的返回值和调用次数仍然完全一样，第一处调用却会收到错误的数。第一篇里[真正改坏一条边的实验](../../../../../examples/mlir/ir-construction/results/wrong-nested.txt)就能暴露它。

三份源文件各取两种条件和 −12 至 12，共 150 组。每次都将四条路径逐一与事先给出的预期核对。另有[传统课原版的五个函数](../../../../../examples/mlir/ir-construction/check_mlir.py)，其中 `shadow` 和 `update` 使用常量 7。它们有各自的预期，不能把两组同名函数当作同一份输入。

## 把验证器诊断与执行结果放在一起 {#让不同的错误在不同地方暴露}

[随文工程](../../../../../examples/mlir/ir-construction/README.md)把同一批已经绑定的树交给树解释器、普通控制流图执行器和两个 C++ 生成器。两份 MLIR 都先验证，再编译到 CPU 执行。这里用到了四种互相补充的观察。

| 刻意制造的变化 | 在哪里发现 |
|---|---|
| 留下 `if c { return x }`，删掉最后的返回 | 源文件在前端被拒绝，绕过前端手工交树给生成器也会报告 `missing return` |
| 在公共出口直接用真侧结果 | [支配检查](./values-ssa.md)指出哪一处使用可能拿不到值 |
| 把循环回边的新值换成旧值 | 类型和支配仍然合规，[运行求和](./loop-carried-values.md#算对了-却没有带走)才看到结果不同 |
| 把 `outside(x)` 提到提前返回之前 | [返回值相同](./region-results.md#把它改写成-select-会怎样)，调用记录却不同 |

检查通过也有范围。[记录](../../../../../examples/mlir/ir-construction/results/trees.txt)列出部分具体输入，完整脚本对 12 棵树分别试了两种条件和 −12 到 12 的整数。加法均不溢出。生成器支持直接读写局部标量、比较、加法、对 `outside` 的调用、分支和没有中途退出的循环。循环体内的 `return`、`break`、`continue` 以及短路逻辑暂时不支持。它也没有实现小语言要求的溢出诊断。若地址能够逃逸，或一次调用能通过别名修改局部变量，只换一张编译时的表就不够了。

<details>
<summary>对照 C++ 和生成物</summary>

在仓库的 `examples/mlir/ir-construction` 目录，把 `LLVM` 设为 LLVM/MLIR 20.1.8 的构建目录。运行环境和依赖见[实验说明](../../../../../examples/mlir/ir-construction/README.md)。

```sh
python3 -B unit.py "$LLVM"
runs/build/from_tree cf --locations \
  < runs/trees.json
runs/build/from_tree scf \
  < runs/trees.json
```

[unit.py](../../../../../examples/mlir/ir-construction/unit.py)里的 `cases` 列出原始树，`tree.bind` 赋予声明编号并检查类型。生成器接收它们的 JSON 表示。打开 [from_tree.cpp](../../../../../examples/mlir/ir-construction/src/from_tree.cpp) 时，从 `sequence` 和 `branch` 就能跟到合流。看 `loop` 可以找到预建的头参数。结构化部分的 `update` 处理不含返回的语句，`finish` 处理必须决定函数返回值的路径。

带 `--locations` 的输出中，`loc("update":3:1)` 指到示例 `update` 的第 3 行。从前端传给生成器的 JSON 只保留行号，列号统一取 1。要指到加号本身还得由前端保留更细的源范围。可以把[结构化版本再次展开](../../../../../examples/mlir/ir-construction/results/trees-scf-cf.mlir)，比较 `@nested` 的调用有几份，实际一次走过几份。

</details>

## 独立实践，构造并运行一段新程序 {#留一段没见过的程序}

```text
fn collect(c: bool, x: i32) -> i32 {
    var p: i32 = x
    var i: i32 = 0
    while i < 2 {
        var x: i32 = p + 1
        if c { p = x }
        outside(x)
        i = i + 1
    }
    if p > 0 { return p }
    return outside(x)
}
```

先合上上面的实现。自己选几组加法不会溢出的输入，写下预期的返回值和每次调用收到的数。再把这个函数翻成一份有完整模块的 MLIR，可以自己选择用块还是区域。给它取名 `@collect`，类型为 `(i1, i32) -> i32`，用 `func.func private @outside(i32) -> i32` 引入记录函数。

用 `mlir-opt collect.mlir` 检查。若想知道自己写的版本实际做了什么，在上面的实验目录里可以这样调用一次。

```sh
python3 -B try_ir.py "$LLVM" \
  collect.mlir collect 1 -1
```

[这个小程序](../../../../../examples/mlir/ir-construction/try_ir.py)会编译并运行你提供的本地代码，只用于自己信任的输入。最后两个数分别给 c 和 x。它只打印观察到的结果，不提供参考实现。最后试着把循环体里的局部声明换成对外面 x 的赋值。原先的输入能分辨两份程序吗？

---

一路读到这里，开头那个“谁来提供结果”的问题已经可以反过来用了。生成下一条操作之前，先找出哪些路径还会走到这里，再确定这些路径分别能提供什么值。从一条加法到整张分块矩阵，这个判断都得成立。

接下来把 `update` 的增量改成零，让出口使用两次 `x`。第 9 章用[同一个 Pass 修改这两份 IR](../rewriting/first-pass.md)，再用本节的调用记录检查改写。还想多看一个旧值与新值的例子，可以选读下面的内存章节。

[回看普通 CFG 的生成](../../traditional-compiler/control-flow/from-tree.md)　[选读内存与效果](../../../../notes/compile/mlir/core/effects.md)　[查 C++ 的构造接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Builders.h)
