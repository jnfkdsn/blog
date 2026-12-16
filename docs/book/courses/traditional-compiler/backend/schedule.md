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

[这份程序](../../../../../examples/traditional/programs/backend.toy)有两条计算链。quick 等着做分支条件，n 还得再经过一次比较才得到 positive。若希望后面的比较尽早有机会开始，先算 n 似乎更好。但 `y + 1` 可能溢出，允许把它提前吗？

## 把必须遵守的次序画出来

先把终结指令留在最后，只调度之前的操作。每条操作是一个点。若一条操作必须先于另一条完成，就从前者向后者连边。

```text
Q    quick = x < 7

N    n = y + 1    ─────→    P    positive = 0 < n
```

`N → P` 是由定义到使用的真依赖。Q 不会失败，不读取内存，也不向外部报告结果。若 N 溢出，提前执行 N 只会让一次无人观察的比较没有发生。若 N 成功，Q 的两个输入都没有变化。所以在这幅图里 Q 和 N 之间无需连边。

把源程序第一句改成 `var quick: bool = outside(3) < 7`。这回 Q 要拆成两步。调用返回整数，比较再得到布尔值。N 没有用到这个整数，但当 `y = 2147483647` 时，调用本应已经发生。提前 N 会让日志从 `[3]` 变成 `[]`。

```text
R = outside(3) ──→ Q = R < 7     数据依赖
          │
          └──────→ N = y + 1 ──→ P
             效果依赖
```

必须先于 N 的是调用 R。纯比较 Q 仍然可以留到 N 之后。把调用和比较当成一个不可分割的点，就看不出这种自由。

再回到 `a[i] = outside(7)`。取址与调用都把结果送给最后的写入。若图里只有两条指向写入的边，两种执行次序都会被接受。源语言还要求下标越界时调用不能发生，得再加一条 `addr → call`。在[两份实际结果](../../../../../examples/traditional/results/backend-failures.txt)里，恰好能看见这两种相反的先后。

## 让一部分操作排成一列

教学后端采用一个便于验证的保守近似。在同一块中，给每个可能失败、接触内存或产生调用效果的操作，连上它前一个同类集合成员。比如

```text
addr → load → add → call → store
```

这个链保留了集合中任意两个操作的原有相对次序。传递性让我们只用连接相邻成员。对外部可见的操作仍按原序执行，而一条纯比较只要输入齐备就能移动。代价也很具体。即便已经知道两次读取地址分离，调度器仍然不会把后一次读取移到前面。

下面是 [schedule](../../../../../examples/traditional/toycc/backend/x86/machine.py) 建图的关键几行。`producer` 只记录本块已经看到的定义。来自形参、φ 或其他块的输入在进入本块时已经可用。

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
python3 -m toycc --emit asm programs/backend.toy --no-schedule --report runs/original.txt -o runs/original.s
python3 -m toycc --emit asm programs/backend.toy --report runs/ordered.txt -o runs/ordered.s
diff -u runs/original.txt runs/ordered.txt
```

在 `plan` 下找到两份不同的顺序。`diff` 发现差异会返回 1。这里把每个点都算成一步，没有建立发射端口、真实指令延迟和缓存模型，不能由这个顺序宣称机器更快。

## 晚做一次比较，多留一个值

`plan` 的两种次序都只在最挤的时刻需要两个位置。换到[第 14 章的 unused](../../../../../examples/traditional/programs/scalar.toy)，先把优化关掉。只看前几行。

```text
var y: i32 = x + 0
var z: bool = y < 4
outside(3)
var t: i32 = x + 1
var u: i32 = a[0]
return 9
```

原先 y 算出来就交给比较，z 随后无人读取。现在 `outside` 后面还连着加法和取址，比只有一步的比较更早被选中。比较推迟到取址之后。它仍须读取 y，于是**提前开始的调用要替一个本可用完的值留出位置**。

```text
原序    求 y → 比较 → 调用 → 加一 → 取址 → 读
调度    求 y → 调用 → 加一 → 取址 → 比较 → 读
```

原先必须跨过调用的有 x、a 的起点和长度。现在还要加上 y。虽然 `x + 0` 一定等于 x，这一轮没有做化简，分配器拿到的是两个名字。调用还会把自己的返回值写到一个位置，即使没人用它，也不能覆盖刚才留下的值。这就是这里的压力峰值从 4 增到 5 的原因。

下表取自[同一份编译记录](../../../../../examples/traditional/results/backend-choices.txt)。固定用两个寄存器做线性扫描。其中只有一个适合保留跨调用的值。

| 中端优化 | 调度 | 最多占用 | 跨调用 | 栈槽 |
|---|---|---:|---:|---:|
| 关 | 关 | 4 | 3 | 2 |
| 关 | 开 | 5 | 4 | 3 |
| 开 | 开 | 4 | 3 | 2 |

最后一行，优化器已经删掉了无人使用的比较，也不再计算 y。仍可能失败的加一和取址还在。试着运行 `python3 -m experiments.backend.backend_demo` 核对记录，在 `unused` 下按顺序找 `lt`、`call` 和 `across call`。

这种由同时需要的值造成的位置需求，称为**寄存器压力**。在第 21 章会从[读点与写点](./conflicts.md)正式算出它。至于多用一个槽是否就得把栈帧加大八个字节，先留个预测，等[栈帧布局](./frame.md)时再验证。
