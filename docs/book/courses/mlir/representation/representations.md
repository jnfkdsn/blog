---
description: 给乘二分块，再把矩阵乘加移入循环。对照三份 IR，追查哪个操作提供完整结果。
keywords: 多层中间表示、IR、Operation、Dialect、方言、分块、生产者融合、mlir-opt、Pass
title: MLIR 如何在同一段程序里保留多层表示
updated: 2027-01-01
pageClass: compact-tables mlir-intro
---

<script setup>
import TileView from './TileView.vue'
</script>

# MLIR 如何在同一段程序里保留多层表示

<span id="同一段程序的几种表示"></span>

一个编译器准备把矩阵乘法分成小块。负责分块的人想把两层循环写出来，知道每次算哪几行、哪几列。负责选择机器指令的人想留下矩阵乘法，知道这一整块计算有机会交给一条矩阵指令。如果现在就把它全部展开为取数、标量乘加和写回，后面还得从循环里重新辨认出矩阵乘法。

这两个人可以在同一份程序上工作。编译器用来分析和改写程序的数据结构称为**中间表示**（Intermediate Representation，IR）。在 MLIR 里，我们可以把外层的分块决定写成循环，同时把块内的计算保留为一次矩阵乘加。两个部分还能独立地继续改写。

要看清这种表示给编译器带来了什么，最好看一次只改了一半的程序。

## 逐元素计算分块，矩阵乘加仍在循环外 {#循环里仍然有矩阵乘法}

设 A 有 3 行 4 列，B 有 4 行 5 列。矩阵乘法的每个累加器从 5 开始，得到中间矩阵 P。再把 P 的每个元素乘二，得到函数要返回的 Y。全章用小整数，所有中间结果都在 32 位有符号整数的表示范围内。

$$
\begin{aligned}
P_{ij}&=5+\sum_{k=0}^3 A_{ik}B_{kj},\\
Y_{ij}&=2P_{ij}.
\end{aligned}
$$

[原程序](../../../../../examples/mlir/ir-construction/inputs/product.mlir)的骨架如下。`%` 开头的名字用来引用一个值。等号左边给结果命名，右边写产生它的操作。为看出计算关系，下面先略去类型和一些参数。`…` 表示省略，完整文件可以交给工具运行。

```text
%c = linalg.fill …             把 3×5 个位置填成 5
%p = linalg.matmul … outs(%c)  以 %c 为初值做矩阵乘加
%y = linalg.generic … ins(%p)  对 %p 逐个元素做乘二
return %y
```

`linalg.matmul` 直接指明运算种类。`linalg.generic` 可以表达很多逐元素计算。要知道这一次做什么，还得展开它的内部。这里有一条 `arith.muli`，把当前元素与整数 2 相乘。**程序在一开始就同时含有整张矩阵的运算和单个整数的运算。**

现在要求一次最多算出 Y 的 2 行 3 列。先按这个要求改写乘二的部分。沿行、列的步长分别是 2 和 3，所以行起点取 0、2，列起点取 0、3。看[只做这一步的输出](../../../../../examples/mlir/ir-construction/results/tile-only.mlir)，注意矩阵乘法和循环谁在前面。

```text
%2 = linalg.matmul …            整张 P
%3 = scf.for … {                依次选择行起点
  %4 = scf.for … {              依次选择列起点
    … 确定边界 …
    %extracted_slice = tensor.extract_slice %2[…]
    %7 = linalg.generic …       只对这片 P 做乘二
    … 把 %7 放回输出 …
  }
  …
}
return %3
```

`scf.for` 表示循环，`tensor.extract_slice` 从张量取出一个切片。矩阵乘法仍在两个循环外面，先给出 15 个结果。循环的每一次迭代才决定取其中哪几个来乘二。编译器已经满足了对 Y 的分块要求，**它完全可以在这里停下来**。

## 从输出块反推输入切片，再把乘加移进循环

还可以让矩阵乘法每次只提供当前需要的那一片 P。这个改变通常叫作**生产者融合**。矩阵乘法生产 P，乘二使用 P。要把生产者放进使用者的循环，先得知道每次迭代到底需要生产什么。

下图使用[实验记录](../../../../../examples/mlir/ir-construction/results/matrices.txt)中 `seed=1` 的输入。先看右下角，再选另一块。上方标出了如果只计算该块，A 和 B 分别需要提供哪些元素。行列从 0 开始。

<TileView />

右下角从 (2, 3) 开始。行数只剩 `3−2=1`，列数只剩 `5−3=2`。以左边的 56 为例，沿公式倒推一步，得知需要 `P[2,3]`。A 的第 2 行是 `[5,6,7,8]`，B 的第 3 列是 `[3,−4,0,4]`。于是

$$
\begin{aligned}
P_{2,3}&=5+15-24+0+32\\
       &=28,\\
Y_{2,3}&=2\times28=56.
\end{aligned}
$$

相邻的 −74 复用 A 的同一行，换成 B 的第 4 列。两个结果都用完了内积的四项。**输出块在边界变小，不会缩短这里的求和范围。** 还要从初值矩阵里取同一位置的两个 5。漏掉初值，第一个输出就会从 56 变为 46。

一般地，块的起点为 $(i,j)$，行列数为 $m=\min(2,3-i)$、$n=\min(3,5-j)$。用局部行列号 $(r,s)$ 来索引这个块。把局部结果按定义展开便有

$$
\begin{aligned}
P^{\rm tile}_{rs}
 &=5+\sum_{k=0}^{3} A_{i+r,k}B_{k,j+s}\\
 &=P_{i+r,j+s}.
\end{aligned}
$$

这一步解释了为什么能把“先算整个 P，再取切片”换成“先切 A、B 和初值，再算局部乘加”。对于每个块内位置，两种算法从相同的初值开始，使用相同的四对输入，甚至可以保留原来的累加次序。乘二只读当前位置的 P，因而也不必等待相邻块完成。若把乘二换成减去**整行**均值，只拿这几列就不足以算出均值，最后这一步推理便失效了。

在[融合后的实际输出](../../../../../examples/mlir/ir-construction/results/tiled.mlir)里，可以逐项认出上述推导。这里保留生成的编号，切片换成便于辨认的短名。

```text
%2 = scf.for … {
  %3 = scf.for … {
    %4 = affine.min …      本块行数 m
    %5 = affine.min …      本块列数 n
    %a = tensor.extract_slice …   m×4
    %b = tensor.extract_slice …   4×n
    %c = tensor.extract_slice …   m×n 个初值
    %6 = linalg.matmul … ins(%a, %b) outs(%c)
    %7 = linalg.generic … ins(%6) {
      … arith.muli …       一个整数乘二
    }
    … tensor.insert_slice %7 …
  }
  …
}
return %2
```

两份输出里都只写了一条 `linalg.matmul`。第一次它提供完整的 P，第二次它在循环体里，调用函数时要分别计算四块。只统计操作名字出现多少次，甚至不能判断这里的乘法是在整张矩阵上做，还是逐块做。还得看它**放在哪里，输入从哪里来，结果交给谁**。

## 操作、方言和抽象层次 {#这些写法怎样放在一起}

MLIR（Multi-Level Intermediate Representation）用共同的单位来组织这些计算，叫作**操作**（Operation）。一次整数乘法、一次矩阵乘加、一个循环、一整个函数，都可以是操作。操作可以接受值、产生值，也可以拥有一段由其他操作组成的程序。

在这套共同结构上，**方言**（Dialect）定义各自的词汇和规则。例如 `scf.for` 的前缀 `scf` 指结构化控制流方言，`linalg.matmul` 来自线性代数方言。一个通用的遍历程序可以走进循环体，数出里面有几条 `linalg.matmul`。但要推导刚才 A、B 的切片，它还得知道矩阵乘法如何用下标访问输入。单凭操作的嵌套结构推不出这个答案。

现在可以区分三件容易混淆的事。

| 想从这份 IR 读出什么 | 本例中的依据 |
|---|---|
| 运算的含义由谁规定 | `linalg.matmul` 保留矩阵乘加的定义，分块前后属于同一方言 |
| 编译器已经做了哪些决定 | 两层显式循环给出了分块次序，乘法所在位置说明是否逐块计算 |
| 后面还有哪些选择 | 块内仍可以展开为标量循环，也可以继续寻找适用的向量或矩阵指令 |

因此不存在一条由方言名排成的固定编译顺序。这里既出现了 `scf` 又保留着 `linalg`，最里面还用到了 `arith`。这些名字也没有说明程序已经分配了几块内存。一个张量值是否需要单独的存储，要等[缓冲化](../buffers/analysis.md)时再判断。

<details>
<summary>用 mlir-opt 并排生成两份分块程序</summary>

在[实验包](../../../../../examples/labs/index.md#mlir)的 `examples/mlir/ir-construction` 目录，使用 LLVM/MLIR 20.1.8。`mlir-opt` 读取被编译的程序和我们指定的变换。两次都读 `product.mlir`，差异只在用于调度的文件。

```sh
mkdir -p runs
for plan in tile-only tile; do
  mlir-opt inputs/product.mlir \
    --transform-preload-library="transform-library-paths=inputs/$plan.mlir" \
    --transform-interpreter --canonicalize --cse \
    > "runs/$plan.out.mlir"
done
```

[第一份调度](../../../../../examples/mlir/ir-construction/inputs/tile-only.mlir)只对使用者分块。[第二份](../../../../../examples/mlir/ir-construction/inputs/tile.mlir)还选出矩阵乘法并将其融合进内层循环。先在两份输出里找到 `linalg.matmul`，从它的第一个输入往回看。是函数参数，还是循环里的切片？再找 `return`，沿它读的值往回看。两份结果都可以由[随文工程](../../../../../examples/mlir/ir-construction/README.md)编译到 CPU，实验只对照输出，不作性能排名。

</details>

## 从 scf.if 的结果到显式跳转 {#把两层表示缩小到一次选择}

还有一处变化比矩阵乘法挪了位置更值得注意。三份程序都只返回一张 `3×5` 的矩阵。沿 `return` 向上找，在各自的文件里查一遍等号左边的定义。

| 程序 | 返回哪个值 | 谁给出整张 Y |
|---|---|---|
| 原程序 | `%y` | 做乘二的 `linalg.generic` |
| 只分块 | `%3` | 最外层的 `scf.for` |
| 分块再融合 | `%2` | 最外层的 `scf.for` |

最后两份程序里的乘二仍然存在，可它最后一次只给出 56 和 −74 两个数。**改写改变了局部计算的范围，必须有别的操作接替它，把完整结果交给后面的代码。** [第 6 章](./loop-carried-values.md#回到那张矩阵)会沿两层循环找回其余 13 个数。

这里先把“接替”这件事单独拿出来。选择语句也能提供结果，拆开它只需追踪一个整数。这是[传统编译原理](../../traditional-compiler/control-flow/ssa.md)里的条件赋值。

```text
fn choose(c: bool, x: i32) -> i32 {
    if c { x = x + 1 }
    return x
}
```

这门小语言要求有符号整数溢出时报告错误。下面两种写法只比较实际执行的加法不会溢出的输入。先让整个选择成为一个有结果的操作。以下是完整的 MLIR 模块。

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

`module` 把函数定义装在一起。`@choose_scf` 是函数名，`%cond` 和 `%x` 分别接收一位的条件和 32 位的整数。`scf.if` 后面的 `-> (i32)` 声明整个选择要交出一个整数。

给 `%x` 传入 10。若条件为真，执行加法，`scf.yield %inc` 把 11 交给包围它的 `scf.if`。若条件为假，`scf.yield %x` 把 10 交给这个选择。两种情况下执行的都是最后那条 `return`，它只引用一个定义 `%selected`。

把选择展开为跳转，`scf.if` 消失了，`return` 不能再引用它的结果。取[转换输出](../../../../../examples/mlir/ir-construction/results/choose-cf.mlir)中的几行，把编号换成有含义的名字。`^` 开头的名字标出跳转目的地。

```text
^yes:
  … 算出 %inc …
  cf.br ^join(%inc : i32)
^no:
  cf.br ^join(%x : i32)
^join(%received: i32):
  cf.br ^exit
^exit:
  return %received : i32
```

真侧跳到 `^join` 时带去 11，假侧带去 10。两条路在这里汇合，由 `%received` 接收这次跳转带来的整数。`^exit` 再使用它。原来选择的结果由**汇合处的参数**接替。下一章将从这两份程序中认出 MLIR 里值的两种来源，操作结果与块参数。

两种变换的论证各有侧重。选择每次只走一条路，沿每条路检查它带去的数即可。矩阵的四个块每次调用都要算，除了检查每块的结果，还得保证拼入新块时没有丢掉先前的结果。仅仅看到 `return` 后的类型没变，两种保证都得不到。

## 编译工具和用户函数分别在何时运行 {#哪一段程序正在运行}

在同一个[随文工程](../../../../../examples/mlir/ir-construction/README.md)里，可以分开观察三个程序。

| 运行的程序 | 它收到什么 | 这一次做了什么 |
|---|---|---|
| [C++ 构造程序](../../../../../examples/mlir/ir-construction/src/choose.cpp) | 写在 C++ 里的构造步骤 | 建立函数、分支及返回操作，打印出[模块](../../../../../examples/mlir/ir-construction/results/choose.mlir) |
| `mlir-opt` | 上面的模块和选定的变换 | 将结构化选择展开为[显式跳转](../../../../../examples/mlir/ir-construction/results/choose-cf.mlir) |
| 继续编译得到的用户函数 | 条件与整数，例如 `false, 10` | 实际走假侧，[返回 10](../../../../../examples/mlir/ir-construction/results/paths.json) |

在工程根目录 `examples/mlir/ir-construction` 运行下面的命令。`convert-scf-to-cf` 是这次选择的 Pass，即一次有明确任务的编译处理。

```sh
mlir-opt results/choose.mlir --convert-scf-to-cf
```

文件里还有一个本来就用跳转写成的 `@choose_increment`。请看第二个函数 `@choose_scf`。输入文件里只有它含有 `scf.if`，输出文件里两条路径都还在。编译工具运行时没有拿到那个 10，也不必知道条件的真假。它需要为将来可能发生的**两种执行**构造一份程序。

从下一章起，我们开始写这样的工具。先看最小的一步。要在真分支里认出 `x + 1`，工具得怎样找到那条加法，又凭什么知道它确实加了 1？

[下一章 · MLIR 的对象模型与定义使用关系](./ir-model.md)　[MLIR 语言参考](https://mlir.llvm.org/docs/LangRef/)　[线性代数方言](https://mlir.llvm.org/docs/Dialects/Linalg/)
