---
description: 从零次迭代到最后一次回传，追踪正数之和。再用同样的推理检查第一章分块写出的矩阵。
keywords: scf.for、iter_args、loop invariant、循环携带值、scf.condition、tensor.insert_slice、循环携带变量
title: 循环携带的值
updated: 2026-12-16
pageClass: compact-tables mlir-intro
---

<script setup>
import LoopTrace from './LoopTrace.vue'
</script>

# 循环携带的值

读完数组的前两项 `[3, −2]`，后面还有多少个数暂时不知道。如果只想求出所有正数的和，合上已经读过的部分，只需记住两个数。下一个读第 2 项，手里已有 3。哪怕后面还有一百万个数，用这两个数也能继续。

```text
s = 0
for i in [0, n):
    if a[i] > 0:
        s = s + a[i]
return s
```

上一章的 `if` 足以说明每次选择交出哪个数。现在有一件新事。第一次选择用 0，以后每次都要用**上一次选择交出的数**。没有第一次选择时，调用者也得拿到一个结果。

## 从部分和推导循环不变量 {#从任意一个停下来的位置看}

把已经处理完的元素个数记作 $i$。我们希望停在任何一个位置时，手里的数都恰好是

$$
S(i)=\sum_{0\le j<i}\max(a_j,0).
$$

这里特意写成 $j<i$。轮到下标 $i$ 时，还没有读它。假如已经有了 $S(i)$，读到一个正数就把它加进去，否则保留原值。两条路交出的数分别是

$$
S(i+1)=
\begin{cases}
S(i)+a_i & a_i>0,\\
S(i) & a_i\le 0.
\end{cases}
$$

从空前缀 $S(0)=0$ 开始，每轮结束都把这句话推进一项。于是轮到检查 $i=n$ 时，就已经有了 $S(n)$。这条在每次检查时都应成立的关系叫**循环不变量**。它连起了初始化、每一次更新和最后的返回。连空数组也包括在内，此时 $S(n)$ 就是 $S(0)$。

下面假定输入可读且不被修改，索引计算可表示，正数之和放得进有符号 `i32`。因为每次只加正数，最后一项能放下，前面的部分和也都能放下。

## scf.for 的初值、iter_args 与循环结果 {#同一个数在程序中的四个位置}

MLIR 的 `scf.for` 自己负责按步长推进下标。部分和怎样变化，要由写循环的人告诉它。先只读下面的骨架，省略中间的选择。

```text
%sum = scf.for %i = %lo to %n step %step
    iter_args(%s = %zero) -> (i32) {
  … 由 %s 和当前元素算出 %next …
  scf.yield %next : i32
}
```

- `%zero` 是从外面带进来的初值，表示 $S(0)$。
- `%s` 是循环体入口的块参数。执行第 $i$ 轮时，它接收 $S(i)$。`iter_args` 里的等号只规定第一次从哪里取值。
- `scf.yield %next` 交出 $S(i+1)$。还有下一轮，就把这个值送到下一轮的 `%s`。
- `%sum` 是整条 `scf.for` 的结果。执行过循环体就取最后一次回传的数，零轮就取初值。

`%s` 在 IR 中只定义了一次。就像同一个函数参数在两次调用中可以接收 10 和 20，同一个块参数在两次进入循环体时也可以接收不同的数。循环外能用的是 `%sum`。即便最后一次算出 `%next` 时两者数值相等，`%next` 也只在循环体内可见。

把选择填回去。`memref<?xi32>` 在这里表示一段长度在运行时取得的一维整数存储。`memref.dim` 读第 0 维的长度，`memref.load` 才读某一项。下标用 `index`，数组里的数和它们的和用 `i32`。函数头上的 `llvm.emit_c_interface` 让后端另外生成方便从 C 调用的入口。

<!-- mlir-example: positive -->
```text
module {
  func.func @positive(%a: memref<?xi32>)
      -> i32
      attributes {llvm.emit_c_interface} {
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    %n = memref.dim %a, %lo : memref<?xi32>
    %zero = arith.constant 0 : i32
    %sum = scf.for %i = %lo to %n
        step %step
        iter_args(%s = %zero) -> (i32) {
      %v = memref.load %a[%i]
        : memref<?xi32>
      %take = arith.cmpi sgt, %v, %zero
        : i32
      %next = scf.if %take -> (i32) {
        %t = arith.addi %s, %v : i32
        scf.yield %t : i32
      } else {
        scf.yield %s : i32
      }
      scf.yield %next : i32
    }
    return %sum : i32
  }
}
```

里面两条 `yield` 各自结束 `if` 的一侧。无论走哪一侧，先得到 `%next`。最外面那条 `yield` 结束的是这一轮循环体。它才决定下次进来时手里有多少。

## scf.yield 传回旧值会发生什么 {#算对了-却没有带走}

先选 `i = 1`，负数让部分和保持在 3。再看 `i = 2`，最后一个正数把 3 变成 7。现在只改循环最外面的那条 `yield`，让它交回 `%s`。回到 `i = 0`，看看第一次差错发生在哪里。

<LoopTrace />

第一轮的选择仍然交出 3。循环却把刚进来时的 0 送了回去。第二轮的 `%s` 已经不能代表读完第一项后的和。哪怕最后一轮加法算得再准，丢掉的前缀也回不来了。

[两份程序的运行记录](../../../../../examples/mlir/ir-construction/results/loops.txt)都来自通过验证的模块。对空数组和 `[−2, 0]`，两份都返回 0。只用这两组输入，错误会一直藏着。`[5]` 就足以让它露出来，正确程序交出 5，回传旧值的程序交出 0。用 `[3, −2, 4]` 又能分辨另一种错误，假如遇到负数便把部分和清零，结果会变成 4。

<details>
<summary>从通用写法看四个输入、两个块参数和一个结果</summary>

```text
%sum = "scf.for"(%lo, %n, %step, %zero) ({
^bb0(%i: index, %s: i32):
  …
  "scf.yield"(%next) : (i32) -> ()
}) : (index, index, index, i32) -> i32
```

四个直接输入中，前三个确定下界、上界和正步长，第四个才是初值。循环体接收当前下标和部分和。数组 `%a` 在更外层定义，由里面的 `load` 直接使用。可以在[对象查询结果](../../../../../examples/mlir/ir-construction/results/model.txt)里核对 `@positive`。

本版 `scf.for` 的三个控制量可以同为 `index` 或同一种不带符号约定的整数类型（signless integer），这里按有符号小于检查上界。下界 $l$、上界 $u$、正步长 $d$ 决定轮数。若 $l\ge u$ 就是零轮，否则是 $\lceil(u-l)/d\rceil$ 轮。把这个数学式翻成机器运算时，要另查中间值能否表示。循环携带的每一项静态类型在迭代间不变，含动态维度的张量在运行时的尺寸仍可能变化。

</details>

## 从 scf.for 到 CFG，回边和出口各用哪个值 {#展开以后-哪里是最后的和}

在 `examples/mlir/ir-construction` 下，用 `mlir-opt inputs/loops.mlir --convert-scf-to-cf` 展开[上面的程序](../../../../../examples/mlir/ir-construction/inputs/loops.mlir)。翻到[实际输出](../../../../../examples/mlir/ir-construction/results/loops-cf.mlir)的 `^bb7`，最后一行是 `return %1 : i32`。找一找 `%1` 的定义。它在**判断还有没有下一项的地方**。

```text
    cf.br ^bb1(%c0, %c0_i32 : index, i32)
^bb1(%0: index, %1: i32):
    %2 = arith.cmpi slt, %0, %dim : index
    cf.cond_br %2, ^bb2, ^bb7
    …
// 两条选择路径在这里汇合
^bb5(%6: i32):
    cf.br ^bb6
^bb6:
    %7 = arith.addi %0, %c1 : index
    cf.br ^bb1(%7, %6 : index, i32)
^bb7:
    return %1 : i32
```

从出口往前数，这个程序有两处汇合。`^bb5` 接收这一次选择交出的 `%6`，它接替了 `%next`。`^bb1` 是循环头，第一次从入口接收两个零，再次到达时从 `^bb6` 接收新下标 `%7` 和刚才的 `%6`。这条返回循环头的边叫**回边**。

沿 `[3, −2, 4]` 走，循环头依次接到 `(0,0) → (1,3) → (2,3) → (3,7)`。总共只读了三项，却到了四次循环头。最后那一次正是退出时刻。循环头支配唯一的出口，`%1` 可以直接在那里用。反倒是 `%6`，空数组从不经过选数的块，直接返回它根本通不过支配检查。

这也解释了错误版本为何只差[回边上的一个实参](../../../../../examples/mlir/ir-construction/results/old-cf.mlir)。它把 `%1` 送回原处，让 `%0` 继续前进。最后下标到了终点，和还停在起点。

## scf.while 的两个区域如何回传和退出 {#退出时需要另算一个值}

`scf.for` 有一个方便之处，最后一次回传的东西就是结果。考虑另一种循环。给定非负整数 10，要找第一个不小于它的完全平方数。从 0 开始试，每次算出平方再决定要不要继续。

```text
i = 0
重复以下两步
    q = i * i
    如果 q >= 10 就返回 q
    i = i + 1
```

回去再试只要一个 `i`。向前走到判断之后，却已经有 `i` 和刚刚算出来的平方 `q`。如果最后一次直接把 `q` 交出去，出口就不用重算一遍。`scf.while` 把“走到判断”和“判真后再回来”分成两个区域，恰好可以让两个方向携带不同的东西。

<!-- mlir-example: square -->
```text
module {
  func.func @first_square(%limit: i64)
      -> i64 {
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %r:2 = scf.while (%i = %z)
        : (i32) -> (i32, i64) {
      %w = arith.extsi %i : i32 to i64
      %q = arith.muli %w, %w : i64
      %more = arith.cmpi slt, %q, %limit
        : i64
      scf.condition(%more) %i, %q
        : i32, i64
    } do {
    ^bb0(%j: i32, %square: i64):
      %k = arith.addi %j, %one : i32
      scf.yield %k : i32
    }
    return %r#1 : i64
  }
}
```

第一个区域叫 before。它接收一个 `i32`，先扩到 `i64` 再算平方。`scf.condition` 的第一个值决定去向，后面两个值一起送出。条件为真，它们进入第二个区域 after，成为 `%j` 和 `%square`。这里增加下标就够了，`%square` 没有用到。`scf.yield` 只把一个 `i32` 送回 before。

条件为假，同一对值直接成为整个循环的两个结果。`%r:2` 给结果组起名，`%r#1` 取其中第二个。

| 进入 before 的下标 | 判断时交出的两个数 | 去向 |
|---|---|---|
| 3 | 3，9 | 进入 after，回传 4 |
| 4 | 4，16 | 退出，返回 16 |

把门槛换成 0，after 一次也不进，before 已经算过一次平方。**最后一次 `condition` 交出的值决定了结果。** 这和 `for` 零轮时原封不动交出初值有明显区别。本例只考虑 $0\leq \mathrm{limit}\leq 10^5$，保证试探和乘法都在可表示范围内。[两区域循环](../../../../notes/compile/mlir/dialects/scf/while.md)还展示了把主要工作放在判断之前的写法。

## 分块循环如何组装完整的输出张量 {#回到那张矩阵}

[第一章](./representations.md)留下的悬念是，逐元素乘二原本交出整张矩阵，分块以后每次只算一小片。最后一片是右下角的两个数，函数却返回外层循环的结果 `%2`。现在可以沿着[编译器生成的名字](../../../../../examples/mlir/ir-construction/results/tiled.mlir)找出另外十三个数是从哪里来的了。

把层层嵌套里的边界和类型略去，只保留整张输出的传递。

```text
%0 = tensor.empty() …
%1 = linalg.fill … 5 …
%2 = scf.for … iter_args(%arg3 = %0) … {
  %3 = scf.for …
      iter_args(%arg5 = %arg3) … {
    … 算出这一小片的结果 %7 …
    %inserted_slice = tensor.insert_slice
        %7 into %arg5[…]
    scf.yield %inserted_slice …
  }
  scf.yield %3 …
}
return %2 …
```

这里有两个容易看反的初值。矩阵乘加要从 5 开始，它取的是 `%1` 对应位置的切片。循环携带的整张输出却从 `%0` 开始，[`tensor.empty`](https://mlir.llvm.org/docs/Dialects/TensorOps/) 只提供形状，其中的元素没有确定的初值。乘二的操作只用矩阵乘加的结果，忽略目的切片中原有的元素。若它要把旧元素也加进去，这种初始化就没有依据了。

看内层循环。`tensor.insert_slice` 产生一张新的、与整张输出同形的张量，对应小片取自 `%7`，其余位置沿用 `%arg5`。这里说的是值的关系，实际会不会分配新内存要等存储转换决定。把第一列块做完，下一列块就能保住已经算过的部分。内层结束时的整张输出 `%3` 又被外层交给下一批行。

| 刚放回的小片起点 | 本次写好 | 已有确定结果的位置数 |
|---|---|---|
| (0, 0) | 2 × 3 | 6 |
| (0, 3) | 2 × 2 | 10 |
| (2, 0) | 1 × 3 | 13 |
| (2, 3) | 1 × 2 | 15 |

这里也有一条不变量。**每次准备处理下一片时，所有已经走过的位置都等于原公式在那些位置的值。** 初始没有走过任何位置。每次插入恰好填好新的一片，之前的片互不重叠，因而都保留下来。最后四片覆盖了整张矩阵，此时才能说 `%2` 接替了原来的 `%y`。只知道二者类型都是 `tensor<3x5xi32>`，还得不出这个结论。

在[实际执行结果](../../../../../examples/mlir/ir-construction/results/matrices.txt)里看 `seed=1`，最后一片是 56 和 −74。第一片左上角的 −16 一直留在结果里。再看输入 A 全零的一组，十五项全是 10，刚好能检查乘加的初值 5 有没有丢失。

拆开第五章的选择，原操作的结果由汇合块参数接替。拆开整张矩阵的计算，原操作的结果由两层循环一点点组成。两次变换都要能向下游解释**现在拿到的值为什么仍然是原来需要的那个值**。

<details>
<summary>补读不同结果个数与类型的约束</summary>

给四个位置清零，不需要把任何一个元素作为循环结果传出。每次写入都发生在 `%buffer` 指向的存储上。最后那个空的 `scf.yield` 也可以由解析器补上。

<!-- mlir-example: for-base-1 -->
```text
module {
  func.func @zero_four(
      %buffer: memref<4xi32>) {
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    scf.for %i = %lb to %ub step %step {
      memref.store %zero, %buffer[%i]
        : memref<4xi32>
      scf.yield
    }
    return
  }
}
```

下面一个结果的例子把部分和改名为 `%acc`，循环结果叫 `%result`。图中从右下方回到 `%acc` 的箭头在零轮时一次也不会走。

![初值进入块参数，本轮计算出的 next 经 yield 交给下一轮的 acc 或最终 result，零轮时直接取初值](./images/for-carried.svg)

<!-- mlir-example: for-zero -->
```text
module {
  func.func @zero_iterations(
      %initial: i32) -> i32 {
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %result = scf.for %i = %zero to %zero
        step %step
        iter_args(%acc = %initial)
        -> (i32) {
      %next = arith.addi %acc, %one : i32
      scf.yield %next : i32
    }
    return %result : i32
  }
}
```

`mlir-opt --canonicalize` 能把它化简成直接返回初值。把上界换成 1，再让循环体交出下标，`index` 对不上 `i32`，验证时就会报错。

<!-- mlir-invalid: for-yield-type | different type -->
```text
module {
  func.func @bad_yield(
      %initial: i32) -> i32 {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %r = scf.for %i = %zero to %one
        step %one
        iter_args(%acc = %initial)
        -> (i32) {
      scf.yield %i : index
    }
    return %r : i32
  }
}
```

最后一份同时计算下标之和与项数。假定所有运算都可表示。每轮的两个新值都由这一轮的旧参数算出，再按位置一起交出。

<!-- mlir-example: for-multiple -->
```text
module {
  func.func @sum_and_count(%n: index)
      -> (index, index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %r:2 = scf.for %i = %zero to %n
        step %one
        iter_args(%sum = %zero,
                  %count = %zero)
        -> (index, index) {
      %sum_next = arith.addi %sum, %i
          : index
      %count_next = arith.addi %count, %one
          : index
      scf.yield %sum_next, %count_next
          : index, index
    }
    return %r#0, %r#1 : index, index
  }
}
```

交换 `yield` 的两个输入以后，能否在最后交换两个返回值，把次序换回来？先用 $n=4$ 试一下，再多走一轮。下面三列来自同一个[循环](../../../../../examples/mlir/ir-construction/inputs/pair.mlir)的[三次编译与执行](../../../../../examples/mlir/ir-construction/results/pair.txt)。

| $n$ | 原程序 | 交换 `yield` | 再交换 `return` |
|---:|---|---|---|
| 1 | (0, 1) | (1, 0) | (0, 1) |
| 3 | (3, 3) | (3, 3) | (3, 3) |
| 4 | (6, 4) | (4, 6) | (6, 4) |
| 5 | (10, 5) | (7, 8) | (8, 7) |

第四轮结束时，看起来只差一次交换。现在先别返回。把两个位置记成 $a,b$。原来的下一步是 $(a+i,b+1)$，换过 `yield` 以后变成 $(b+1,a+i)$。进入第五轮时，错误循环拿到的是 $(4,6)$，于是在 $i=4$ 时算出 $(6+1,4+4)=(7,8)$。这两个数无论怎样排列也得不到 10。

为什么第四轮能蒙对？走完三轮，两个循环恰好都在 $(3,3)$。此时把下一对结果交换一次，看上去确实只影响了顺序。可第一格下次还要加下标，第二格下次还要加一。**回传的位置决定下一轮怎样计算，返回的位置只决定调用者怎样接收。** 检查每次到达循环头时第一个参数是否仍是前缀和、第二个是否仍是项数，第一轮结束就能发现错误。

</details>

[下一章 · 符号表、作用域与区域隔离](./symbols.md)　[结构化控制流参考](https://mlir.llvm.org/docs/Dialects/SCFDialect/)　[20.1.8 的循环定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)　[展开为分支的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp)
