---
description: 同一个模块里可以既有循环又有矩阵乘法。再看一条选择如何改写成跳转，仍然交出原来的结果。
keywords: 多层中间表示、Operation、Dialect、mlir-opt
title: MLIR 如何在同一段程序里保留多层表示
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

<script setup>
import TileView from './TileView.vue'
</script>

# MLIR 如何在同一段程序里保留多层表示

<span id="同一段程序的几种表示"></span>

在处理两个矩阵的 Python 程序里，`C = A @ B` 一行就说清了要算什么。要让处理器执行它，还得决定先算哪几行、一次算几列、局部结果放在哪里。编译器每做一个决定，手里的程序通常也要跟着变。

假设第一步只打算把输出分成小块。写成一组循环，块的边界一目了然。可是，如果连块内的乘法也拆成许多次取数、相乘和相加，下一步想选用矩阵指令时，又要从这些细节里认出矩阵乘法。**能不能把已经决定的循环写出来，同时让尚待处理的矩阵乘法保持原样？**

## 循环里仍然有矩阵乘法

来看一个把矩阵乘法和逐元素计算放在一起的例子。A 有 3 行 4 列，B 有 4 行 5 列。先从 5 开始累加乘积，再把每个结果乘 2。这样，稍后在编译器的中间表示（Intermediate Representation，IR）里，既能找到整块矩阵乘加，又能找到单个整数的乘法。第 i 行、第 j 列的输出为

$$
Y_{ij}=2\left(5+\sum_{k=0}^{3} A_{ik} B_{kj}\right).
$$

这里用小整数，假定计算都在可表示范围内。现在沿输出行每次前进 2，沿输出列每次前进 3。一共会落在四个起点上。点一下右下角那一块，注意哪些维度变短了。

<TileView />

在右下角，输出只剩 1 行 2 列。取 A 的最后一行和 B 的最后两列，仍要把长度为 4 的内积算完。换句话说，这一块仍然能交给一个矩阵乘法去做，只是输入形状变成了 `1×4` 和 `4×2`。

在[编译器实际生成的 IR](../../../../../examples/mlir/ir-construction/results/tiled.mlir) 里，先略去操作数、类型和传递中间结果的几行，只保留下面这部分嵌套。缩进表示谁的内部还有一段程序。

```text
scf.for               选择输出的行
  scf.for             选择输出的列
    affine.min × 2    确定行数、列数
    tensor.extract_slice × 3
    linalg.matmul     计算局部矩阵乘加
    tensor.extract_slice
    linalg.generic    逐个处理块内结果
      arith.muli      一个整数乘二
    tensor.insert_slice  放回输出
```

两层 `scf.for` 已经让我们能逐块跟踪计算。`linalg.matmul` 仍然明说这里要完成哪一种运算。再往下看，同样在这段循环里，乘二已经具体到单个整数的 `arith.muli`。**同一个函数里，几种抽象程度可以同时存在。** 这就是 MLIR（Multi-Level Intermediate Representation）中“多层”的一种实际含义。

## 方言和抽象层次是一回事吗 {#这些写法怎样放在一起}

MLIR 给一次加法、一个循环和一整个函数提供了共同的表示单位，叫作**操作**（Operation）。一次加法可以接收两个值、产生一个值。一个循环除了接收边界等输入，还能拥有一段包含其他操作的程序。这样一层套一层，走进循环体就能看见乘法，走进逐元素计算又能看见整数运算。

操作的全名通常有一个前缀。例如 `scf.for` 来自结构化控制流方言 `scf`，`linalg.matmul` 来自线性代数方言 `linalg`。**方言**（Dialect）把一组相关的操作、类型或属性及其规则组织在一起。通用工具可以沿相同的结构遍历所有操作。要判断能否改变求和次序，还得知道计算的含义和数值约定，光看嵌套不够。

方言名也不能当作编译进度。分块前的整次乘法和分块后的局部乘法都叫 `linalg.matmul`。同一场变换引入了 `scf` 和 `tensor` 的操作，仍然保留了 `linalg` 的操作。后续还可以只改其中一部分。MLIR 给编译器作者提供了组织这些表示和变换的工具，具体保留什么、何时展开，要由编译器来选。

## 从 scf.if 的结果到显式跳转 {#把两层表示缩小到一次选择}

上面省略的几行里，有两行值得先捡回来。翻到[原程序](../../../../../examples/mlir/ir-construction/inputs/product.mlir)和[分块后的程序](../../../../../examples/mlir/ir-construction/results/tiled.mlir)末尾，看看函数究竟返回谁。

```text
分块前    return %y : tensor<3x5xi32>
分块后    return %2 : tensor<3x5xi32>
```

沿着等号左边的名字往上找。`%y` 来自对整张矩阵做乘二的 `linalg.generic`。分块以后，这个操作还在，可它最后一次只算出了右下角的两个数。拿这两个数怎么也交不出整张矩阵。现在提供 `%2` 的是**最外层的循环**。

一个循环怎么会有结果？先把四次计算缩成两条路，每次只走一条，输出也缩成一个整数。这样就能单独看清一件事，**当编译器拆开一段计算，谁接替它给后面的操作提供结果**。等到[第六章](./loop-carried-values.md#回到那张矩阵)，再把四块拼回去。

下面沿用[传统编译原理](../../traditional-compiler/control-flow/ssa.md)中的小程序。

```text
fn choose(c: bool, x: i32) -> i32 {
    if c { x = x + 1 }
    return x
}
```

这门小语言要求有符号整数溢出时报告错误。接下来的选择只比较实际执行的加法不会溢出的输入。传入 10 时，若条件为真，最后读到 11。条件为假，赋值没有发生，最后读到的仍是 10。

保留 `if` 结构，可以把整个选择看作一个**有结果的操作**。这是一个完整的 MLIR 模块。第一次读只跟着 `%x` 和 `%selected` 走即可。

<!-- mlir-example: first-choice -->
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

`module` 把函数定义装在一起。`@choose_scf` 是函数名，`%cond` 和 `%x` 分别接收一位的条件和 32 位的输入。`%` 开头的名字让后面的操作能引用前面得到的值。

真侧先产生整数 1，再把加法结果 `%inc` 交给 `scf.if`。假侧直接交出 `%x`。这两个交接点写成 `scf.yield`。走真侧，`%selected` 就取 `%inc`。走假侧，它就取原值。最后一行只读这个结果，无须知道走了哪一侧。

现在让编译器把选择展开成显式跳转。下图只画控制转移和传值，标签已经换成便于辨认的名字。

```text
入口按条件跳转
  真 → 做加法 → 带着新值去汇合
  假 →          带着原值去汇合

汇合处接收一个数 → 返回这个数
```

展开以后，已经没有一条 `scf.if` 可以提供结果了。**汇合处接收的那个数，接替了原先整个选择的结果。** 源程序只写了一次 `return x`。在这两份 IR 中，我们分别能从一个操作、一组跳转中解释这个 x 是怎么来的。第 4、5 章会把两种写法都造出来，检查这次交接。

## 编译工具和用户函数分别在何时运行 {#哪一段程序正在运行}

刚才说“让编译器展开选择”时，手里并没有 10 这个输入。可以把下面三件事分开做。

| 运行的程序 | 它收到什么 | 这一次做了什么 |
|---|---|---|
| [C++ 构造程序](../../../../../examples/mlir/ir-construction/src/choose.cpp) | 源码里写好的构造步骤 | 建立函数、两个分支及返回操作，打印出[模块](../../../../../examples/mlir/ir-construction/results/choose.mlir) |
| `mlir-opt` | 上面的模块和指定的变换 | 把结构化选择展开为[显式跳转](../../../../../examples/mlir/ir-construction/results/choose-cf.mlir) |
| 编译得到的用户函数 | 条件与整数，例如 `false, 10` | 实际走假侧，返回 10 |

`mlir-opt` 是运行编译变换的工具。这里由我们在命令行选择一个叫 `convert-scf-to-cf` 的 Pass，即一次有明确任务的编译处理。用 LLVM 20.1.8，在[实验包](../../../../../examples/labs/index.md#mlir)的 `examples/mlir/ir-construction` 目录运行下面的命令。单独下载了上表的模块，也可以把命令中的路径换成文件的保存位置。

```sh
mlir-opt results/choose.mlir --convert-scf-to-cf
```

在输出的 `@choose_scf` 里，`scf.if` 消失了，两条路径却都还在。工具此刻没有一个具体条件可以用来选路。要观察一次调用，还得继续编译并从宿主程序传入参数。[配套实验](../../../../../examples/mlir/ir-construction/README.md)把这几步分开保存了。

回到矩阵乘法，编译工具也只需在程序里写下一份循环体。四个输出块的计算发生在调用函数时。理解这种区别后，就可以开始看编译器本身怎样工作了。先走进真分支，取出其中最普通的 `x + 1`，看看它在内存里究竟由哪些对象组成。

[下一章 · MLIR 的对象模型与定义使用关系](./ir-model.md)　[MLIR 语言参考](https://mlir.llvm.org/docs/LangRef/)　[分块前的程序](../../../../../examples/mlir/ir-construction/inputs/product.mlir)　[这次使用的变换](../../../../../examples/mlir/ir-construction/inputs/tile.mlir)
