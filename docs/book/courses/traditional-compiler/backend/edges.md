---
title: 从 φ 表生成边上的复制
description: 把每条 φ 拆给它的前驱。看编译器怎样为一条临界边造出新块，并保留分支方向。
keywords: 退出 SSA、φ 消除、拆分临界边、边上复制
updated: 2026-12-16
pageClass: compact-tables
---

# 从 φ 表生成边上的复制

[第 12 章](../construction/copies.md)已经说明，φ 的输入用在各自的边上，同一条边上的赋值要一起生效。现在要把这个约定变成一个真正修改控制流图的程序。

我们的后端做两次决定。先在虚拟名字上确定**哪条路径要传哪些值**。等寄存器和栈槽都定下来，再决定**机器到底需要哪些移动**。也可以先引入新的虚拟临时量，排出一份确实保留所有旧值的顺序。这里等到分配以后，能先删掉已经同址的复制，再看还剩下哪些位置需要交换。若直接照表逐行改写，第一行就可能毁掉下一行要用的旧值。

## 把按结果排列的表转过来

在 [backend.toy](../../../../../examples/traditional/programs/backend.toy) 的 `choose(flag,n)` 里，条件为真时把 x 更新为 `outside(7)`，否则沿用 n，最后返回 `x + n`。合流处 x 的两个来源不同。

```text
B1    t = call outside(7)      B2    沿用 n
      jump B3                       jump B3

B3    x = φ [t, B1] [n, B2]
      return x + n
```

从 B1 来时，给 x 的位置送 t。从 B2 来时，给同一位置送 n。形参 n 在 B3 还要单独读取。不能因为一条路上 x 和 n 相同，就在整个函数中把它们当作同一个值。

每个 `ir.phis[b]` 按结果名索引，里面又按前驱索引。新表改用边作键。先略去单纯复制的追溯，核心只有三层循环。

```python
edges = {}
for b, phis in ir.phis.items():
    for dest, incoming in phis.items():
        for p, source in incoming.items():
            edges.setdefault((p, b), []).append((dest, source))
```

于是原来写在 B3 块头的定义，变成 B1、B2 两处都能写的目的位置。我们已经离开了单赋值形式。每条到达 B3 的路径必须恰好执行它对应的那一组复制。[实际输出](../../../../../examples/traditional/results/backend-scan.txt)里 x 叫 `v2.1`，B1 和 B2 末尾都出现了写它的 `parallel`。

## 分支的一个目标需要单独改道

再看[第 14 章的 route](../optimization/conditional.md)。先关掉优化。入口给 x 赋 1，进入循环体后会把它改成 7 再 `break`。B1 能直接退出到 B3，也能去 B2。B3 既接受 B1 的 1，又接受 B2 的 7。

```text
    B1                     B1
   ↙  ↘                   ↙  ↘
 B2    │      变为       B2    E
   ↘  ↙                   ↘  ↙
    B3                     B3
```

在 B3 开头无条件写 1，会把 B2 送来的 7 盖掉。若放在 B1 的末尾，两条路都会执行它。在这份小程序里，走 B2 时多写的 1 还会被 7 覆盖，单看最终结果甚至发现不了。但要把这变成通用规则，还须证明另一路不需要那个位置里的旧值，并处理它与分支输入的干涉。

[place_edges](../../../../../examples/traditional/toycc/backend/x86/machine.py)选择了一个更容易验证的规则。先保存原图的后继表和入度。对于每一条有复制的边 `p → b`，按下面的顺序找位置。

| 原图条件 | 放置位置 | 凭什么只在需要时执行 |
|---|---|---|
| p 只有一个后继 | p 的终结指令之前 | 正常离开 p 一定去 b |
| 否则，b 只有一个前驱 | b 的开头 | 进入 b 一定来自 p |
| 两边都无法保证 | 新块 `E_p_b` | 只有这一条边转去新块 |

最后一种就是拆分临界边。要改的是分支的某一个目标，另一条路必须继续指向原来的块。看[选择结果](../../../../../examples/traditional/results/backend-scalar.txt)中的四行。

```text
B1         jl 4 t0.1 B2 E_B1_B3
B2         parallel ('v1.1', 7)
E_B1_B3    parallel ('v1.1', 1)
           jump B3
```

这里只摘录 B2 的复制，B2 随后仍跳到 B3。新块会追加到块表末尾，执行顺序由跳转决定。若直接沿用拆边前的后继表去算活跃性，`E_B1_B3` 就从分析中消失了。下一章会从修改后的终结指令重新读出边。

## 要让两条路都接受检验

原来的 k 等于 5，永远从 B2 走。即便忘记发射新块里的复制，只测这一份输入仍有可能成功。[回归测试](../../../../../examples/traditional/tests/test_backend.py)把 k 改为参数，保留其余结构。

```sh
python3 -m unittest tests.test_backend.Execution.test_distinct_edge_outcomes
```

当 k 为 4，沿新块带去 1，后面的 `x < 5` 为真，返回 99 并记录 99。当 k 为 5，从 B2 带去 7，返回 8，记录为空。现在两组复制都有机会影响最终结果。

若同一个块头有三条 φ，前面三层循环会为同一条边收集三对名字。它们虽然排在列表里，语义上却不能按列表顺序直接执行。
