---
title: 死代码消除与可观察行为
description: 从一条失去用户的赋值逆向清理计算链。追到加法、读取和调用时，判断哪一步仍会改变宿主观察到的行为。
keywords: 死代码消除、DCE、使用计数、副作用、失败语义
updated: 2026-12-16
pageClass: compact-tables
---

# 死代码消除与可观察行为

[`unused`](../../../../../examples/traditional/programs/scalar.toy) 的返回值写死为 9。下面哪几行能消失？

```text
fn unused(a: [i32], x: i32) -> i32 {
    var y: i32 = x + 0
    var z: bool = y < 4
    outside(3)
    var t: i32 = x + 1
    var u: i32 = a[0]
    return 9
}
```

观察三次调用。给 a 一格有效的内存，x 取 2，宿主先收到 3，函数返回 9。把 a 换成空视图，仍收到 3，随后得到越界错误。把 x 也换成最大正整数，这回先发生的是溢出，根本来不及检查 a。

三份记录已经说明，单凭“返回时用不到它”删去 t 和 u 的初始化，会改掉程序的含义。

## 从链的末端往回删

先看前两行。把 SSA 名字缩短，保留局部变量初始化时的复制。

```text
s = add x 0
y = set s
b = lt y 4
z = set b
```

最初 s、y、b 各有一个用户，只有 z 没人读。给 z 赋值的 `set` 只复制一个已经算好的布尔值。删除它，b 就失去了最后一个用户。比较也可以安全删除，于是 y、s 依次失去用户。加 0 对任何合法的 i32 都不会溢出，最后这条也能删除。

这是局部**死代码消除**（DCE）最小的一套算法。把“没有用户”且“单独拿掉这次求值也安全”的定义放进队列。每删一条，就取消它对每个输入的使用。某个输入失去最后一个用户时，再检查它是否也满足这两个条件。

[`dce`](../../../../../examples/traditional/toycc/transforms/scalar.py) 按**使用这个值的指令数**计数。`sub r x x` 是 x 的一个用户，删除时也只扣一次。若数的是操作数出现的次数，就得加二、减二。还得把分支条件、返回、存储和每条 φ 的实参都算进去。尤其不能因为 `store` 没有结果名字，就忽略它对地址和值的使用。

把上面四条指令放进实现里，`counts` 记每个名字的用户数，`removable` 只收录可安全删除的定义，值是它用到的名字集合。初始时 `removable["z"] = {"b"}`，`counts["b"] = 1`。工作队列里只有 z。

```python
    dead = {v for v in removable if counts[v] == 0}
    work = deque(sorted(dead))
    while work:
        v = work.popleft()
        del ir.types[v]
        for x in removable[v]:
            counts[x] -= 1
            if counts[x] == 0 and x in removable:
                dead.add(x)
                work.append(x)
```

弹出 z 时，b 的计数从 1 降为 0，队列就会收到 b。这样沿输入回溯，只访问刚失去用户的那部分程序。`dead` 留住已经决定删除的名字，最后统一过滤普通指令和 φ，避免边遍历指令表边移动其中的位置。

## 碰到哪一步应该停

处理后半段时也从复制开始。删掉给 t 赋值的 `set`，它的输入来自 `add x 1`。这次加法有可能失败，删除到此为止。

u 的初始化更有意思。第 8 章把它拆成了三步。

```text
p = addr a 0     检查下标并得到位置
v = load p       读取已经通过检查的那一格
u = set v
```

这门语言借来的数组在调用期间一直有效，没有并发修改、易失读取或设备寄存器。越界检查就在 `addr` 里。去掉 `set` 之后，没人用 v，可以跳过普通的 `load`。但即便再也没人用 p，仍要知道 a 是不是空视图。

最后[实际留下的指令](../../../../../examples/traditional/results/opt-propagation.txt)只有四条。

```text
call t2.1 3
add  t3.1 v1 1
addr t4.1 v0 0
ret  9
```

前三条的结果都没有用户。第一条会留下调用记录，后两条各自可能截断执行。若改成一般的函数调用，即使知道它从不写内存，也可能困在循环里。删除调用让原本一直运行的函数突然返回，同样改变了行为。

可以在本地把两种失败分开看。

```sh
python3 -m toycc --emit ssa programs/scalar.toy --entry unused \
    --opt --memory 6 --run 0:0 2
python3 -m toycc --emit ssa programs/scalar.toy --entry unused \
    --opt --memory 6 --run 0:0 2147483647
```

## 两种看似相同的删除

回头看 [`route`](./prune.md)。那里的 `outside(99)` 也有可见效果，为什么能删？因为没有执行会到达它所在的块。这里的 `outside(3)` 每次都会到达，哪怕它的结果再也无人使用，也要执行。**一个证明说这条指令不会运行，另一个证明说省去一次本会发生的求值没有影响。**

把 `route` 的变化从头串起来，传播让条件变成常量，删边让 φ 失去一种来源，清理再拿掉为旧条件服务的赋值。最后剩下沿四次跳转到达的 `ret 8`。这个清理器没有合并只有一条跳转的块，也不会主动打破互相引用、无人从外部读取的 φ 环。环里每个值仍有用户，工作队列里连第一个候选都没有。

还有一种写入比 φ 环更难看出用途。`a[0] = 1` 在 SSA 里根本不定义一个结果。要知道它的影响有没有被人看见，就得离开标量名字，去追踪下一次访问的是哪一格内存。
