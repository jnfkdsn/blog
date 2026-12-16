---
title: φ 的沿边使用与 SSA 活跃性
description: 区分块入口、入边和跳转指令上的使用，重新求 mark 的循环活跃性，再对照 MLIR 的实测输出。
keywords: SSA 活跃性、phi use、edge liveness、块参数、MLIR Liveness
updated: 2026-12-16
pageClass: compact-tables
---

# φ 的沿边使用与 SSA 活跃性

当 [`mark`](./reaching.md) 还用同一个 `v4` 表示 i 时，我们算出返回块 B3 的入口需要 a 和 i。现在编译器给 i 编了四个版本。再次问“进 B3 要保留哪个 i”，答案竟取决于我们站在入边的哪一端。

## 一块里能同时读到两个输入吗

先把循环拿开，留下两条路。a 和 b 在各自的分支里才定义，z 在分支以前已有定义。

```text
L   a = …              R   b = …
    jump J                 jump J

J   v = φ [a, L], [b, R]
    r = v + z
    return r
```

站在加法前面，需要 v 和 z。再向前跨过 φ 这条定义，v 不用由外面准备，z 仍要保留。至于拿什么数交给 v，得看从哪边来。走 L 要准备 a 和 z，走 R 要准备 b 和 z。

若把 a、b 都填入 J 的普通 USE，逆向传播就会同时把它们送往 L 和 R。此时连 b 都要在 L 的出口活跃，可 L 上根本没有这个定义。[LLVM 对 φ 的规定](https://llvm.org/docs/LangRef.html#phi-instruction)把每个输入的使用视为发生在它对应的那条入边上。它给了我们一个更准确的切分位置。

| 停下的位置 | 仍需提供的名字 |
|---|---|
| L → J，取实参时 | a、z |
| R → J，取实参时 | b、z |
| J 的块头，不含沿边取实参，尚未计入 φ 结果 | z |
| J 内，φ 结果已经可用，准备做加法 | v、z |

第三行是我们选择的**记账位置**。它单独记下从两边直接穿过块头的那部分需求。机器不必真的在中间停一次。

## 把这四行写成方程

记第三行的集合为 $\mathrm{IN}[J]$。定义集合 DEF 包括块头所有 φ 的结果。计算 USE 时，先把这些结果标为已经定义，再按顺序看普通指令。另给每条边一张小表，$\mathrm{PhiUse}(P,J)$ 收下 J 的所有 φ 中来自 P 的名字，常量无需保留。把这张表简记成 $U_{P,J}$，把走这条边要保留的名字记成 $L_{P,J}$。下面没有块名的集合都属于前驱 P。

$$
\begin{gathered}
L_{P,J}=\mathrm{IN}[J]\cup U_{P,J}\\
\mathrm{OUT}=\bigcup_{J\in\mathrm{succ}(P)}L_{P,J}\\
\mathrm{IN}=\mathrm{USE}\cup(\mathrm{OUT}\setminus\mathrm{DEF}).
\end{gathered}
$$

先把边上要读的输入加给这条边，再对所有出边求并，最后逆着 P 的指令求入口需求。在 [`liveness`](../../../../../examples/traditional/first/dataflow.py) 里，边上的使用集合预先算一次，随后还是让 IN 的变化通知前驱。没有 φ 时，第一行就退回到前面的普通活跃性方程。

若手边已有加法前的集合 `{v, z}`，则要先减去 φ 结果，再添上对应边的实参。两种公式选的起点不同。即使一个 φ 的结果暂时没有使用者，当前 IR 的输入也仍计作使用。消掉这条死指令再重算，才会得到新的需求。

## 再进一次循环头

把 [`mark` 改名后的程序](../../../../../examples/traditional/first/results/edge-live.txt) 摘出几行。左边的名字是 SSA 定义，右边保留传来它们的控制流边。

```text
A     v4.3 = 0
B1    v4.1 = φ [v4.3, A],  [v4.4, B5]
B2    v4.4 = v4.1 + 1
B3    v4.2 = φ [v4.1, B1], [v4.4, B4]
      return v4.2 - a[0]
```

只看返回块。右操作数要经由 a 取数，左操作数在本块定义。因此 `IN[B3] = {v0}`，v0 代表 a。把 B3 的 φ 拆回两侧，再把循环头也展开，得到

| 边 | 这条边传给 φ 的值 | 还要直接带过去的名字 |
|---|---|---|
| B1 → B3 | v4.1 | a |
| B4 → B3 | v4.4 | a |
| A → B1 | v4.3 | a、b、n、old |
| B5 → B1 | v4.4 | a、b、n、old |

现在可以回答开头的问题了。原变量 i 在 B3 **活入**，所以改名前确实需要在这里合流。改名后，两个输入各在自己的边上被读，新名字 v4.2 又由 B3 自己定义，B3 的 IN 里连一个 i 的版本也没有。这两份分析分别服务于决定在哪里放 φ，以及已经放好以后各条路还要保留什么。

## 在 MLIR 里查的是哪一个时刻

[第 7 章的 `choose`](../../../../../examples/traditional/first/merge.mlir) 用块参数表达同一关系。真分支把加一的结果送到 J，假分支送原来的 x。没有 z 这样的值直接穿过 J。

```text
^T:
  %one = arith.constant 1 : i32
  %x1 = arith.addi %x0, %one : i32
  cf.br ^J(%x1 : i32)
^F:
  cf.br ^J(%x0 : i32)
^J(%x2: i32):
  return %x2 : i32
```

查看 MLIR 20.1.8 的[活跃性输出](../../../../../examples/traditional/first/results/mlir-live.txt)。在 `choose` 中，1、2 号块分别对应 T、F。`CurrentlyLive` 在第一条 `cf.br` 上列出 `val_3`，即加法结果，第二条列出 `arg1@0`，即入口的 x。两个块的 `LiveOut` 一栏却都空着。

原因就在语法里。这里的跳转指令自己读取了实参。查 **`cf.br` 这条指令处**，看得见它正在用的值。查**基本块结束后**，J 已经用自己的块参数表示收到的数，旧名字也没有别的用途了。[这份实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/Liveness.cpp#L53-L108)的块级集合与我们把 φ 输入记在边上的做法可以同时成立。把这两个读数对齐，首先要找到两份表示分别把使用写在了哪里。
