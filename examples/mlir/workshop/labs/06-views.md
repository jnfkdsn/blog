---
title: 实验 6　顺序循环、共享视图与首次失败
description: 在已有标量编译器中加入循环与数组借用，核对回边、第一次出错前的写入和事件，以及窗口外的存储。
outline: [2, 3]
---

# 实验 6　顺序循环、共享视图与首次失败

[实验 5](./05-analysis.md)编译的 `lift` 先把过大的整数限制在 31，再加一。把它连续用在三个数上，看起来只需要多写一个循环。

```text
fn sweep(a: [i32], b: [i32], n: i32) -> i32 {
    var i: i32 = 0
    while i < n {
        b[i] = lift(a[i])
        i = i + 1
    }
    return i
}
```

调用者只有一块存储 `[2, 9, 7, 0]`。他要求从头三格读，向末三格写。第一轮从位置 0 读出 2，向位置 1 写入 3。**第二轮用到的 `a[1]` 就在位置 1。** 它与刚写过的 `b[0]` 是同一格。于是第二轮读到 3，第三轮读到 4。函数返回 3，调用者拿回 `[2, 3, 4, 5]`。

如果误把传入的 `a` 复制成一个新数组，返回值仍然是 3，留在原处的却是 `[2, 3, 10, 8]`。到这里，只对照函数返回值已经不足以判断编译是否正确。

[下载编译器构造与演进实验包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

本项先交付按源程序顺序执行的版本，包括出错以前的每一笔写入。下一项才考虑把多轮计算合起来。命令从 `examples/mlir/workshop` 运行。读源码与观察执行只用 Python 3.10+，原生调用在 Linux x86-64 上进行。

## 先把循环接到标量入口

先暂时去掉数组。[count.toy](../arrays/count.toy) 仍然用前五项的两个参数。条件也会调用记录器。

```text
fn count(c: bool, x: i32) -> i32 {
    var end: i32 = 0
    if c { end = 3 }
    var i: i32 = 0
    while outside(i) < end {
        x = x + 1
        i = i + 1
    }
    return x
}
```

```sh
python3 arrays.py --source --case count
python3 arrays.py --tree --case count
```

| 实参 | 结果 | `outside` 收到的整数 |
|---|---|---|
| `false, 7` | 7 | 0 |
| `true, 7` | 10 | 0，1，2，3 |
| `true, 2147483646` | 溢出 | 0，1 |

零轮也要判断一次。正常完成三轮后，条件还要读一次 3 才能决定退出。最后一行在第二轮更新 `x` 时已经失败，所以既不交付下一轮的 `i`，也不会再判断一次。对读自己生成的 IR 时，把一次正常退出和一次失败退出分开追。哪几个值从入口传入？[回边](https://jnfkdsn.github.io/blog/book/courses/mlir/representation/loop-carried-values.html)每次更新什么？若失败后还多记录了 2，先在这里找原因。

沿用自己的工程，对照新版 [main.py](../starter/main.py) 接收 [v3 请求](../ARRAYS.md)，保留原来的生成器、Pass 与 v1、v2 分派。`count` 交付的目标仍由实验 4 的标量宿主调用。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 arrays.py --stage baseline --case count --opt "$opt" -- python3 "$project/main.py"
```

## 视图改变坐标，存储仍然共享

一个视图由块编号、起点和长度确定。下面的 `forward` 正是开头的调用。`a[1]` 对应块 0 的 `0 + 1`，`b[0]` 对应同一块的 `1 + 0`。两个坐标各自在视图内合法。

```json
{"name":"forward","blocks":[[2,9,7,0]],"a":[0,0,3],"b":[0,1,3],"n":3,"repeat":1}
```

```sh
python3 arrays.py --case sweep --tree
python3 arrays.py --source --trial forward --trial same --trial reverse
python3 arrays.py --source --trial reuse
```

[完整程序](../arrays/sweep.toy)的赋值节点 `store` 有两个子节点。第一个 `addr` 求出要写的位置，第二个通过 `load` 读取元素再调用 `lift`。`addr` 带着对视图和下标的引用。它表示一次还需要检查的寻址，不能在生成树时就把某一次调用的起点填进去。

`reuse` 让两个视图从同一格开始，在同一块存储上连续调用两次。第一次留下 `[3, 10, 8, 0]`，第二次留下 `[4, 11, 9, 0]`。事件和结果槽每次重新初始化，存储则沿用上一次的终态。若测试程序把两个视图分别复制，或者每轮都恢复原数组，编译器就没有机会遇到题目中的调用。

## 一次赋值可能在三个位置停止

在 [prefix.toy](../arrays/prefix.toy) 中，循环体的赋值换成了

```text
b[i] = outside(a[i]) + 1
```

取 `n = 2`，底层存储为 `[2, 2147483647, 7, 0]`。`a` 从位置 0 开始，`b` 从位置 2 开始。第一轮总能把位置 2 改成 3。到第二轮，赋值先确定写入位置，再计算右侧，最后才写入。

| 调用 | `a`、`b` 长度 | 第二轮首先失败的计算 | 全部事件 |
|---|---|---|---|
| `short-b` | 2，1 | 确定 `b[1]` 的位置 | 2 |
| `short-a` | 1，2 | 读取 `a[1]` | 2 |
| `full` | 2，2 | 最大整数加一 | 2，2147483647 |

```sh
python3 arrays.py --source --case prefix --trial short-b --trial short-a --trial full
python3 arrays.py --source --case indices --trial short-b
```

三次留下的存储完全相同，都是 `[2, 2147483647, 3, 0]`。前两次连状态与事件也相同。因此，单看外部记录还分不清程序停在了哪一处寻址。[indices.toy](../arrays/indices.toy) 在目的下标上也加了记录。请解释最后一条命令中的 `[0, 2, 1]` 各来自哪里，再设计一对调用，让交换左右求值次序的实现留下不同的证据。

注意区分两种“太短”。若起点加长度已经超过底层分配，宿主根本不能建立这个视图。`short-b` 的视图本身完全合法，只是源程序试图访问它没有的第二个元素。入口若发现 `n` 过大就立即报告越界，会把第一轮写入也抹掉。把 `n` 改成负数，循环连一次寻址都不需要执行。

## 独立链接，比较整块存储

[调用者](../host/arrays.c)传入两组基址、起点和长度，以及 `n` 和结果槽。基址指向完整分配。起点和长度都按元素计。状态 0 交付整数，1 表示溢出，2 表示越界。两个失败出口都保留槽初值，已经发生的事件与写入继续有效。

先用[故障目标](../host/view-probe.c)认识检查器。下面两次 `n` 都是零。第一条检查的两个视图为空。第二条检查中有一段可写的视图，条件却没有允许任何一次写入。

```sh
mkdir -p runs
cc -std=c11 -c host/view-probe.c -o runs/view-probe.o
python3 arrays.py --object runs/view-probe.o --trial zero
python3 arrays.py --object runs/view-probe.o --trial idle
```

第二条应当指出 `blocks[1][2]` 从应有的 23 变成了 0。程序返回 0，事件为空，单看这两项会接受它。

现在换成自己的目标。先试带错误出口的输入，再试有共享存储的程序。

```sh
python3 arrays.py --stage baseline --case prefix --opt "$opt" -- python3 "$project/main.py"
python3 arrays.py --stage baseline --case sweep --opt "$opt" -- python3 "$project/main.py"
```

每条命令编译一次。请交付能由独立宿主链接的 `ws_array`、从检查点继续生成目标的命令和一份带条件的自备循环。选一次出错的调用，沿真实 IR 找到最后一次已提交的写和第一次没有执行的写。保留该版本作为[实验 7 的顺序参照](./07-recognition.md)。
