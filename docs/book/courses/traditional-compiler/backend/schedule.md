---
title: 基本块内的指令调度
description: 从数据依赖和失败次序建立有向图，实现一个按剩余路径长度选指令的调度器。
keywords: 局部调度、指令调度、关键路径、寄存器压力、调度依赖
updated: 2026-12-16
pageClass: compact-tables
---

# 基本块内的指令调度

在同一个基本块里，先算 `x < 7` 还是先算 `y + 1`？

```text
fn plan(x: i32, y: i32) -> bool {
    var quick: bool = x < 7
    var n: i32 = y + 1
    var positive: bool = 0 < n
    if quick { return positive }
    return false
}
```

[这份程序](../../../../../examples/traditional/first/backend.toy)有两条计算链。quick 等着做分支条件，n 还得再经过一次比较才得到 positive。若希望后面的比较尽早有机会开始，先算 n 似乎更好。但 `y + 1` 可能溢出，允许把它提前吗？

## 把必须遵守的次序画出来

先把终结指令留在最后，只调度之前的操作。每条操作是一个点。若一条操作必须先于另一条完成，就从前者向后者连边。

```text
Q    quick = x < 7

N    n = y + 1    ─────→    P    positive = 0 < n
```

`N → P` 是由定义到使用的真依赖。Q 不会失败，不读取内存，也不向外部报告结果。若 N 溢出，提前执行 N 只会让一次无人观察的比较没有发生。若 N 成功，Q 的两个输入都没有变化。所以在这幅图里 Q 和 N 之间无需连边。

现在把 Q 换成 `outside(3)`。新图中仍然没人把调用的结果交给 N，可是当 `y = 2147483647` 时，调用本应已经发生。提前 N 会让日志从 `[3]` 变成 `[]`。于是需要加一条效果依赖。

再回到 `a[i] = outside(7)`。取址与调用都把结果送给最后的写入。若图里只有两条指向写入的边，两种执行次序都会被接受。源语言还要求下标越界时调用不能发生，得再加一条 `addr → call`。在[两份实际结果](../../../../../examples/traditional/first/results/backend-failures.txt)里，恰好能看见这两种相反的先后。

## 让一部分操作排成一列

教学后端采用一个便于验证的保守近似。在同一块中，给每个可能失败、接触内存或产生调用效果的操作，连上它前一个同类集合成员。比如

```text
addr → load → add → call → store
```

这个链保留了集合中任意两个操作的原有相对次序。传递性让我们只用连接相邻成员。对外部可见的操作仍按原序执行，而一条纯比较只要输入齐备就能移动。代价也很具体。即便已经知道两次读取地址分离，调度器仍然不会把后一次读取移到前面。

下面是 [schedule](../../../../../examples/traditional/first/machine.py) 建图的关键几行。`producer` 只记录本块已经看到的定义。来自形参、φ 或其他块的输入在进入本块时已经可用。

```python
deps = {producer[x] for x in reads(inst) if x in producer}
if inst[0] in ORDERED:
    if last is not None:
        deps.add(last)
    last = i
pred.append(deps)
```

此时操作数仍是 SSA 名字。选择阶段把比较与跳转、算术与溢出检查分别视为不可拆的整体。若换成分配之后的机器指令，两个不同的值可能复用同一个寄存器，还要处理先读后写、先写后写和标志寄存器被改写的约束。

## 从合法次序里挑一个

对每个点 i，令 h(i) 为从它出发最长路径上的操作数目。没有后继的点取 1。有后继的点取所有后继高度的最大值再加 1。图里的边从原序较早的位置指向较晚的位置，所以从后往前扫描一次就够了。

```python
height = [1] * len(body)
for i in reversed(range(len(body))):
    for p in pred[i]:
        height[p] = max(height[p], 1 + height[i])
```

每次找出前驱都已排好的点，称为就绪集合。优先选择高度最大的点，同高沿用原序。取走点后再检查哪些点变成就绪。这是一种列表调度。

| 已经排好 | 就绪点与高度 | 取走 |
|---|---|---|
| 空 | Q 1，N 2 | N |
| N | Q 1，P 1 | Q |
| N、Q | P 1 | P |

得到 N、Q、P。P 不会出现在 N 之前，因为只要 N 还没排好，P 就不在就绪集合。只要图无环，剩余点中总能找到一个没有剩余前驱的点。这个理由既保证了算法会结束，也说明**合法性由建图和就绪条件承担，优先级只影响选哪一个合法结果**。

```sh
mkdir -p runs
python3 x86.py backend.toy --no-schedule --report runs/original.txt -o runs/original.s
python3 x86.py backend.toy --report runs/ordered.txt -o runs/ordered.s
diff -u runs/original.txt runs/ordered.txt
```

在 `plan` 下找到两份不同的顺序。`diff` 发现差异会返回 1。这里把每个点都算成一步，没有建立发射端口、真实指令延迟和缓存模型，不能由这个顺序宣称机器更快。

提前产生一个值还有另一个后果。若它的使用处离得很远，在这段时间里它要和更多结果同时占用位置。这就是调度与寄存器压力之间的联系。要真的数清楚，还差一件事。合流处的 φ 究竟在哪个时刻读，在哪个时刻写？
