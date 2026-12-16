---
title: 活跃变量与逆向数据流
description: 沿着使用反推哪些旧值还需要保留，弄清先读后写、分支和没有出口的循环会怎样改变答案。
keywords: 活跃性、live variables、live-in、live-out、USE、DEF、反向数据流
updated: 2026-12-16
pageClass: compact-tables
---

# 活跃变量与逆向数据流

看这两段只有两条指令的程序。它们都读了 i，都写了 i，也都把一个数交给 `outside`。

```text
左边                  右边
outside(i)           i = 0
i = 0                outside(i)
```

假如在进入程序段之前丢掉 i 的旧值，左边无法正确调用，右边却毫无影响。要为入口保留一个值，得有机会在它被覆盖以前读到它。

从位置 p 出发，只要**存在**一条路径，在重新定义 x 之前就会使用 x，我们就说 x 在 p **活跃**。一次未来的使用足以让当前值活跃，哪怕另一路立刻返回。我们沿着图上的可能路径计算，连那些最终会被别的优化删去的读取也先算作使用。

## 在两条指令中间停一下

把 [`mark` 的 B2](../../../../../examples/traditional/first/results/mark.txt) 展开。`v4` 是 i，`v3` 是 old。第一行的加法和第二行的赋值分开，正好能看见同一个名字所指的值何时换了。

```text
①  add t3 v4 1
②  set v4 t3
③  lt  t4 v3 v4
④  br  t4 B4 B5
```

从末尾倒着看。③ 要用 i，所以 ② 刚结束时 i 活跃。越过 ② 往前一步，这个需求由 ② 定义的新值满足了。此时需要保留的是 t3。接着越过 ①，t3 也有了着落，可要做加法又必须知道旧 i。**i 在 ① 之前活跃，在 ① 和 ② 之间不活跃，在 ② 之后重新活跃。**

把任一指令 I 后面需要的名字记成 $L_{\rm after}$。往回跨过指令，先扣掉它定义的名字 W，再加上它读取的名字 R。

$$
L_{\rm before}=R\cup(L_{\rm after}\setminus W).
$$

两步的先后值得细看。若用一条指令写 `i = i + 1`，左右都有 i。先加读取再减写入，就会连加法要用的旧 i 一起删掉。

## 块内的 USE 和 DEF

从块里往入口追溯，只有在首次定义之前的读才会要求外面供应，收进 $\mathrm{USE}$。凡是本块定义过的名字都收进 $\mathrm{DEF}$。顺着指令扫一遍就能同时算出它们。

```python
use, defs = set(), set()
for inst in code:
    use |= uses(inst) - defs
    if (v := definition(inst)) is not None:
        defs.add(v)
```

B2 的 USE 是 `{v3, v4}`，DEF 是 `{t3, v4, t4}`。两个集合允许相交。③ 虽然读了 v4，却没有给 USE 作贡献。换掉 ①，让 t3 直接等于常数，v4 就从 USE 消失，③ 的代码一字没动。

还有些指令长得像赋值，意义却不同。B4 的 `store t5 t6` 读取位置 t5 和待写入的数 t6，改变位置里的内容。这条指令没有给 t5 这个名字重新赋值。把 t5 放进 DEF 会掩盖地址计算的用途。

## 逆着回边传播

块出口需要准备下一个块可能读到的所有值。取每个后继 S 的入口集合求并，返回块的出口为空。返回指令本身的操作数照常算在块内。下式没有下标的集合都属于当前块 B。

$$
\begin{aligned}
\mathrm{OUT}&=\bigcup_{S\in\mathrm{succ}(B)}\mathrm{IN}[S]\\
\mathrm{IN}&=\mathrm{USE}\cup(\mathrm{OUT}\setminus\mathrm{DEF}).
\end{aligned}
$$

现在选一个在 B1 完全没有出现的名字 b，跟踪它怎么进入 B1 的活入集合。B4 要用 b 求地址。B2 有机会走到 B4，又没有重写 b，于是进入 B2 时就得有 b。B1 可能去 B2，所以 b 继续传到 B1。到这里还没有完。B5 的跳转目标恰好是 B1，下一轮可能用 b，**这一轮选择不写数组的 B5 也得保留 b**。B5 的需求再传回 B2，已没有新变化。

把 v0 到 v4 依次换回 a、b、n、old、i，就能读出[全部结果](../../../../../examples/traditional/first/results/flow.txt)。

| 块 | 入口需要 | 出口需要 |
|---|---|---|
| A | a、b、n | a、b、n、old、i |
| B1、B2、B5 | a、b、n、old、i | a、b、n、old、i |
| B4 | a、b、i | a、i |
| B3 | a、i | 空 |

在 B2 出口，b 有两条路可供使用，old 却只沿 B5 一侧有用。块级并集没有承诺每个后继都要所有名字。

## 没有返回指令的函数

```text
A → H
H   outside(x)
    jump H
```

这个函数永远不会返回，第一次调用却确实要读 x。若只从 `return` 出发搜索能影响出口的指令，连 H 也找不到。逆向分析说的是**谁的答案依赖谁**。先从入口正向找出全部可达块，再让其中每一块都有机会报告局部使用，就不会漏掉这样的环。

[活跃性讲义](https://www.cs.cornell.edu/courses/cs4120/2023sp/notes/dataflow/)还用同一个定义讨论了不可行路径带来的保守估计。对我们的编译器而言，多保留一个值可能多产生一处合流。漏掉一个将被读取的值，却可能使生成的程序再也得不到正确结果。
