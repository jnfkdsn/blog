---
title: 并行复制的顺序化算法
description: 从交换走到带分叉的复制图，推导安全写入的条件，再用一个临时位置打破任意长度的环。
keywords: 并行复制、顺序化、复制环、环消解、交换
updated: 2026-12-16
pageClass: compact-tables
---

<script setup>
import CopySteps from './CopySteps.vue'
</script>

# 并行复制的顺序化算法

```text
fn swap(x: i32, y: i32, n: i32) -> i32 {
    while 0 < n {
        var old: i32 = x
        x = y
        y = old
        n = n - 1
    }
    return x - y
}
```

源程序已经小心地用 old 保存了 x。奇怪的是，看[后端收到的回边请求](../../../../../examples/traditional/results/backend-scan.txt)，old 却不见了。

```text
B2    sub t1.1 v2.1 1
      parallel ('v0.1','v1.1') ('v1.1','v0.1') ('v2.1','t1.1')
      jump B1
```

原因在 SSA 中。假设本轮循环头收到的值叫 X 和 Y。声明 old 只是给 X 起了另一个名字，下面两次赋值分别得到 Y 和 X。指令选择器把这些单纯复制追到原值，保留了“下轮 x 取本轮 Y，下轮 y 取本轮 X”。只要两项都从旧状态取值，old 就不必作为单独的变量保留。

于是后端反而需要自己找到一个能保住旧值的位置。

## 怎样找出可以立刻写入的目的

把 `parallel` 看成一张从目的到源的表。下面先用位置名，不区分寄存器和栈槽。每个目的至多出现一次，同一个源却可以被读取多次。

```text
X ← Y      Y ← X      N ← T      Z ← X
```

多加的一项 Z 用来观察同一个旧值有两个读者时会怎样。若先执行 `X ← Y`，Y 和 Z 就再也取不到旧 X。反过来先写 Z 呢？其余三项都不读旧 Z，覆盖它没有损失。N 同样如此。

所以每一步要寻找的是**不再出现在源集合中的目的**。将对应复制发射出去，从表中去掉这一项。旧状态里仍被请求的值都还在，剩下的问题缩小了。

## 没有这样的目的时，为什么一定有环

先去掉 `X ← X` 这样的自复制。现在还有 k 个不同的目的和 k 次源引用。如果每个目的都至少被读一次，k 次引用正好全部用完。每个目的恰好也作一次源，没有剩余名额留给常量、外部位置或同一个源的另一次读取。

这意味着表中剩下的关系是一组互不相交的环。任选一个位置，把它的旧值保存到空闲的 tmp。把表中来自它的引用改成 tmp，就能安全地写这个位置，环也变成了一条链。

下图把三种次序放在一起。试着沿每一步找到 31。若它在最后一个使用者读取之前消失，后面再拷贝多少次也无法恢复。

<CopySteps />

## 把推导写成顺序化程序

下面的代码可以单独运行。实参 `pairs` 的各个目的互不相同，`temp` 是专门保留的空闲位置，位置名都用字符串，常量用数字。

```python
def order(pairs, temp):
    todo = {d: s for d, s in pairs if d != s}
    while todo:
        sources = set(todo.values())
        free = next((d for d in todo if d not in sources), None)
        if free is not None:
            yield free, todo.pop(free)
        else:
            old = next(iter(todo))
            yield temp, old
            todo = {d: temp if s == old else s
                    for d, s in todo.items()}

print(list(order([("X","Y"), ("Y","X"), ("N","T")], "tmp")))
```

输出顺序是 `N ← T`、`tmp ← X`、`X ← Y`、`Y ← tmp`。发射普通复制时表项数减一。打破一个环时虽然项数没变，下一步却一定有能执行的复制。只要 tmp 还出现在源集合中，就有一项源引用来自目的集合之外，仍然存在安全的目的。所以等到再次需要打破环，上一轮借用的 tmp 一定已经空闲。一个临时位置就够了。

这个实现每步重建源集合，最坏会花二次时间。可以为每个位置维护剩余读取次数，用一个队列保存计数归零的目的。它与[死代码删除时的工作队列](../optimization/dead.md)几乎在做同一件事，最后一个读者消失，相关位置就有了新的处理机会。

## 顺序化要等到什么时候

真正的 [serialize](../../../../../examples/traditional/toycc/backend/x86/machine.py) 先拒绝重复目的和临时位置冲突。它要到**位置已经分配以后**才运行。若两个名字已经同处一个位置，就不必复制。若分配让原来互不相同的输入输出位置连成环，仍能在这个时刻发现。

[枚举测试](../../../../../examples/traditional/tests/test_backend.py)给一至五个目的各自选择任一旧位置或一个额外源，逐个比较顺序执行与同时读取的结果。要让这份证明适用于真实栈帧，还有一个前提。不同位置名不能暗中占用同一片存储。下一章从这个前提出发，找出哪些值必须分开。
