---
title: 自然循环与循环不变量外提
description: 从支配树识别自然循环，求出循环体和前置块。把一次比较移出循环，再用零次执行和失败前的调用检验移动条件。
keywords: 自然循环、回边、归纳变量、前置块、LICM、推测执行
updated: 2026-12-16
pageClass: compact-tables
---

<script setup>
import LoopMotion from './LoopMotion.vue'
</script>

# 自然循环与循环不变量外提

循环让一条指令有了两种计数方式。它在程序里只写了一次，运行时却可能算上百万次。把它移到循环外，指令总数可以一条也不减，执行次数却变了。

[`report`](../../../../../examples/traditional/programs/motion.toy) 每次迭代都要做两次比较。把 i 和 n 作比较，决定还要不要继续。把 limit 和 x 作比较，决定是否报告当前的 i。

```text
fn report(n: i32, x: i32, limit: i32) -> i32 {
    var i: i32 = 0
    while i < n {
        if limit < x { outside(i) }
        i = i + 1
    }
    return i
}
```

循环体里那次比较的两个输入始终来自函数入口。把这个布尔值在进入循环前算一次，循环里仍然可以每次根据它选择分支。优化器先要在已经没有 `while` 的图上找到这个“循环前”。

## 从回边圈出自然循环

把[原始 SSA](../../../../../examples/traditional/results/opt-cost.txt)里两条比较保留下来，缩写其余指令。图中的 flag 是第二条比较的结果。

<LoopMotion />

图里带底色的区域是循环。先沿着回边走一轮，再选 0 次，看哪一条比较即使在循环体完全不执行时也得做。

只要能走到 B6，就已经经过 B1。换句话说，B1 支配 B6。像 B6→B1 这样，**目标支配起点**的边称为这里的回边。B1 是循环头（header），发出回边的 B6 是闩块（latch）。判断依据是路径关系，打印时块的前后顺序没有作用。

从 B6 逆着前驱往回走，可以找出哪些块能参与下一轮。先收到 B4、B5，再收到 B2，最后遇到 B1 就停。把头也算上，得到自然循环 `{B1, B2, B4, B5, B6}`。B3 无法回到 B1，留在外面。A 虽然能到 B6，但必须先经过 B1，逆向搜索在这里已经停住了。

循环内外也可以从 φ 的两组输入看出来。A 只负责带来起点。沿 B6 回来时，i 由本轮旧值加一得到。这种按固定步长推进的值叫基本**归纳变量**。它每轮在变，却变得足够有规律，后面可以用迭代编号表示访问的下标。

A 是 B1 唯一的循环外前驱，而且只有通往 B1 的一条出边。这样的块叫**前置块**（preheader）。在 A 的跳转之前插入一条指令，每次从外面进入循环时只会执行一次。如果 A 还有一条路完全绕开循环，把指令放在 A 就会连那条路也一起影响。通常可以拆出一个专用块。[教学实现](../../../../../examples/traditional/toycc/transforms/loop_opt.py)只处理已经有合适前置块的自然循环。

## 从输入开始找不变量

先在循环内标出所有定义，包括循环头的 φ。扫一遍指令，两个输入都在循环外定义的 `lt limit x` 立刻满足值不变的条件。另一方面，`lt i n` 和 `add i 1` 都依赖循环里的 φ。

把第一条比较移动到 A 后，它的结果也成了循环外定义。如果还有别的纯计算依赖它，下一遍可能找到更多不变量。重复直到再也找不到能移动的指令。这就是循环不变量外提（LICM）的一种实现。

```text
              原来                         外提后
A             jump B1                      flag = limit < x
                                           jump B1
B2            flag = limit < x             br flag B4 B5
              br flag B4 B5
```

原来定义在 B2 的 flag，现在可以沿 A→B1→B2 供给分支。B1 的两个前驱没变，回边也没变。`outside(i)` 仍留在 B4，保留每一轮各自的实参和执行次数。

## 值固定，也可能不能提前求

将循环体换成 [`risky`](../../../../../examples/traditional/programs/motion.toy) 中的两句。

```text
outside(i)
outside(x + 1)
```

x 没有变化。给它取最大正整数，想象先把加法搬到 A。

| n | 原程序 | 先求 x + 1 |
|---|---|---|
| 0 | 循环体一次也不进，返回 0 | 溢出 |
| 1 | 先记录 0，再溢出 | 溢出，日志为空 |

即便加一道 `n > 0` 的保护，把零次执行排除了，第二行仍然是反例。要提前一次可能失败的求值，还得保留失败之前本来会发生的事情。

再把要移动的指令换成 `load p`。即便位置每轮都一样，仍要检查循环里的存储和调用能不能改它。`load` 可以在[结果无人使用时删除](./dead.md)，却不因此就能提到所有写入之前。看看[这两个循环](../../../../../examples/traditional/comparisons/loop_optimization/bias.c)，它们每轮都执行 `y[i] = x[i] + *p`。设 `x = [10, 20]`，`y = [1, 0]`。当 `p` 指向 `y[0]` 时，第一轮把偏置从 1 改成 11，第二轮算出 `20 + 11 = 31`。把 `*p` 提前读出来，第二轮就成了 `20 + 1 = 21`。

另一种写法给输出指针加了 `restrict`，调用者用独立的变量保存偏置。[Clang 14 生成的 IR](../../../../../examples/traditional/comparisons/loop_optimization/results/bias.ll) 把对 `%p` 的读取放在 `for.body.lr.ph`，只在确认至少执行一轮后读一次。对照普通版本，读取仍在循环体中。[实验手册](../../../../../examples/traditional/comparisons/loop_optimization/README.md)给出了两次调用和重建 IR 的命令。

这一版 [`licm`](../../../../../examples/traditional/toycc/transforms/loop_opt.py) 只移动输入已经在循环外、没有可见效果、可以保证求值成功的标量指令。它不移动内存读取。这个限制让我们即使把计算放到原先不会执行它的路径上，也能说明为何观察不到差别。

运行 `python3 -m experiments.optimization.opt_demo cost`，先看 `report` 中比较的位置，再看完全没动的 `risky`。当 n 为 0 时，外提后会比原程序**多做一次**比较。一次变换合法，并不保证每组输入都会从中受益。[LLVM 的循环术语](https://llvm.org/docs/LoopTerminology.html)还区分循环头执行次数与回边经过次数，估算收益时也要分清自己在数哪一个。
