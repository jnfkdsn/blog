---
title: 优化次序、不动点与编译预算
description: 从一个仍在的分支逆查它依赖的值，比较两种优化次序的逐轮输出，区分漏掉的机会、规则本身的限制和迭代预算。
keywords: 优化流水线、Pass、编译预算、优化次序、不动点、收敛
updated: 2026-12-16
pageClass: compact-tables
---

# 优化次序、不动点与编译预算

这台编译器已经能转发存储、折叠比较、删除不可达块。一次把这些优化全开，下面的函数却可能还带着原来的条件分支。

```text
fn decide(a: [i32]) -> i32 {
    a[0] = 7
    if a[0] < 5 { return outside(99) }
    return a[0] + 1
}
```

第一格有效时，写完 7 就能断定不会调用 `outside`。第一格无效时，函数在写入前已经失败。**两种情况下，调用都不可能发生。** 我们先写下这个独立于优化器的判断，才有办法认出它漏掉了什么。

## 从留在程序中的指令倒推

一次针对某类分析或改写的程序遍历，常称为一个 pass。把第 14–16 章实现的几个 pass 交给[同一个驱动程序](../../../../../examples/traditional/toycc/transforms/optimizer.py)，按默认次序各做一次。第一轮结束后，[快照](../../../../../examples/traditional/results/opt-ordering.txt)的入口仍有这样几行。

```text
addr  t0.1 v0 0
store t0.1 7
lt    t3.1 7 5
br    t3.1 B1 B2
```

先问最后一行。`prune` 看到的条件是名字 `t3.1`，它只会简化拿到布尔常量的分支。再向上看，比较的两个输入明明都是常量。折叠为什么没算出来？

往回翻到 `constants` 运行时的版本。那时比较读的是 `t2.1`，来自 `load`。直到稍后 `forward` 运行，7 才从存储传到比较。这一轮里，能算出答案的 pass 已经过去了。

| 需要的事实 | 谁提供 | 谁消费 |
|---|---|---|
| 第一格刚写入 7 | 存储转发 | 比较的常量折叠 |
| 分支条件为假 | 常量传播 | 分支简化 |
| 调用所在的块不可达 | 改写跳转后的可达性分析 | 不可达块删除 |
| 旧条件已经没有用户 | 使用关系更新 | 死代码消除 |

这样倒推，比按名字猜“应该再开哪一种优化”更容易定位问题。我们甚至知道需要重做的第一步在哪里。

## 调换顺序能解决多少

[`python3 -m experiments.optimization.opt_demo ordering`](../../../../../examples/traditional/experiments/optimization/opt_demo.py) 在同一份 [memory.toy](../../../../../examples/traditional/programs/memory.toy) 上试了两种次序。下表只列出会改动 `decide` 的步骤。

| 方案 | 第一轮 | 第二轮 | 第三轮 |
|---|---|---|---|
| 先传播，再转发 | 合并地址检查，转发出 7 | 折叠，删边，清理 | 无变化 |
| 先转发，再传播 | 合并检查，转发，折叠，删边，清理 | 无变化 | 已停 |

两种次序得到的出口里都还有一次 `load`。这一次不能再怪执行顺序了。写 7 在入口 A，读取在 B2。即使 A 现在只剩通往 B2 的一条出边，[块内转发](./forwarding.md)进入新块时仍从空表开始。重跑一百次也跨不过这条边。

若要继续优化，可以合并满足条件的相邻块，或让转发沿着支配关系传播内存事实。后一种办法到了多前驱的合流点，还要决定哪些事实在每条路上都成立。**错过一次机会和分析根本表达不了那项事实，修法不同。**

反过来，若某个下标本身是 `2 - 2`，在折叠之前，转发器可能认不出它和常量 0 是同一个下标。没有哪个简单的先后顺序能一次解决这两种相反的需求。

## 什么时候停止

第 9 章的求解器固定一张图，反复更新事实。本章的每一轮可能连图都换了。一种稳妥的起点是给每个 pass 记录是否真的改动了程序。只有完整一轮什么都没变，才报告这套规则在这里已经稳定。

[`optimize`](../../../../../examples/traditional/toycc/transforms/optimizer.py) 对比每一步前后的块、φ 和类型表，默认最多跑八轮。八轮是为了在实验中限制反复改写的成本。最后一轮仍有变化时，报告 `converged=False`，交回已经通过结构检查的版本。下面的调用可以单独观察一轮。

```python
from experiments.optimization.opt_demo import build
from toycc.transforms.optimizer import optimize
from toycc.ir.ssa_ir import dump

functions, source = build("memory")
one, report = optimize(functions, source, budget=1)
print(report.converged)
dump(one["decide"])
```

报告没收敛，不能据此说程序算错了。正确性应当由**每次改写**保证。即使用户要求在第一轮中途停下，也不能依赖下一轮才把一条悬空的 φ 输入修好。

引入更多规则后还可能出现来回改写。设一条规则把 `x+x` 规范成 `2*x`，另一条为了偏好的目标指令又展开回去。两步都声称做了工作，轮末甚至能得到轮初的程序。需要规定规范化的方向，或把依赖机器的展开推迟到另一阶段。预算只能限制损失，不能解释这种反复。

## 保留能重放的过程

```sh
python3 -m experiments.optimization.opt_demo ordering
python3 -m toycc --emit ssa programs/memory.toy --entry decide \
    --method idf --opt --trace
```

前一条命令略过没有改动 `decide` 的步骤，便于比较次序。后一条保留所有边界，包括原始 SSA。若一个优化在旧图上得到了正确事实，后一个优化改了图，第三个优化却仍拿那份事实来作决定，就可能从“少删一条”走向“多删了不该删的一条”。
