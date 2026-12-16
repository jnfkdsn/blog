---
title: 跨基本块的内存优化与 MemorySSA
description: 沿两条路追查同一次读取。借 LLVM 的 MemoryPhi 看清哪些写入可能到达这里，再用别名信息排除不相干的写入。
keywords: MemorySSA、MemoryPhi、别名分析、存储转发、跨块内存优化、GVN
updated: 2026-12-16
pageClass: compact-tables
---

# 跨基本块的内存优化与 MemorySSA

回到 `mark` 最后的 `return i - a[0]`。我们已经能说出左边的 i 来自哪次赋值。现在把右边的读取也写到那幅图上。沿正常出口离开，第一格还保存着进入循环时的值。沿 `break` 离开，中间却多了一笔对 `b[0]` 的写入。

如果在合流点把前面知道的内容全部忘掉，重新读一次就好。这也正是[块内转发器](../../../../../examples/traditional/toycc/transforms/memory_opt.py)的做法。可如果只在**其中一条路上**需要重新读呢？

## 对同一段内存历史，向前和向后各问一次

把 `mark` 的两种来路留下，把循环暂时拿掉。为了让结果一眼可见，入口先写 7，分支里可能写 9。假设两个位置都有效，执行期间不会失效。

```text
entry    *a = 7
         如果 change 为真，去 write
         否则直接去 join

write    *b = 9
         去 join

join     return *a
```

站在 `join` 往前看，直接来的路上，可以用 7 代替读取。经由 `write` 的路上，若 a 和 b 恰好指向同一格，读到的就是 9。若它们分离，仍会读到 7。能否复用一个值，取决于它所覆盖的内容从产生之后到读取之前是否还有效。

换个方向，站在 `entry` 的写入处向后看。即使能保证 a 和 b 指向同一格，也不能把写 7 删掉，因为 `change` 为假时，没人会用 9 去覆盖它。这时要证明的是原值在被观察之前一定会被覆盖。

| 想做的变换 | 要从访问历史中找出的证据 |
|---|---|
| 复用一次读取 | 前一次读到的那部分内容至今没有被改动 |
| 转发一次存储 | 一次已知写入覆盖本次读取的全部范围，中间没有干扰 |
| 删除一次存储 | 在每条相关路径上，后面的写入都来得及覆盖旧内容，且覆盖前没有观察者 |
| 把已知内容带过调用 | 在本例的单线程程序中，只读调用正常返回后，所需内容仍在 |
| 跨过调用删除先前写入 | 还得排除调用读取旧值、提前失败使宿主看见旧值等情况，并证明后续覆盖 |

如果每遇到一个读取都回头遍历所有路径，十次相邻的读取可能反复经过同一批块。我们希望把“哪些操作可能改变内存，哪些路径在这里汇合”先记录下来。至于某次写入到底会不会影响手头这个地址，可以等查询时再决定。

## MemoryPhi 汇合的是什么

打开[对应的 LLVM IR](../../../../../examples/traditional/comparisons/llvm/memory-join.ll)。先看没有附加约定的 `read_after`。在 `examples/traditional` 目录用 LLVM 14 打印它的 [MemorySSA 分析结果](../../../../../examples/traditional/results/opt-memoryssa.txt)。

```sh
opt-14 -passes='print<memoryssa>' -disable-output comparisons/llvm/memory-join.ll
```

把注释里的编号保留下来，所得关系如下。

```text
entry    1 = MemoryDef(liveOnEntry)     写 *a
write    2 = MemoryDef(1)               写 *b
join     3 = MemoryPhi({entry,1},{write,2})
             MemoryUse(3)               读 *a
```

`liveOnEntry` 代表函数入口已有的内存状态。写 a 产生一个新版本 1。走过写 b 的路径，版本变为 2，直接跳到 `join` 则仍是 1。`MemoryPhi` 把这两种来路记在一起。读取本身不更新内存，在这份输出里它所依赖的版本是 3。

这里的 1、2、3 都是**分析节点的编号**。程序不会为它们复制三份数组，也不能把 3 当成读出的整数。即便整个函数有上百次访问，沿着这条关系追查，也能先跳过大批只做标量运算的指令。

## 只改变一项别名约定

文件中的第二个函数 `separate` 在参数 a 上加了 [`noalias`](https://releases.llvm.org/14.0.0/docs/LangRef.html#parameter-attributes)。对本例而言，调用者承诺，不能在同一次执行里既通过 a 写这格，又通过独立的 b 写同一格。这个承诺必须有依据。给允许任意重叠的 `mark` 直接贴上这个属性，会丢掉合法的调用方式。

比较两个函数的 `join`，这次最值得看的是括号里的编号。

| LLVM 14 打印的节点 | `read_after` | `separate` |
|---|---|---|
| 合流版本 | `3 = MemoryPhi(…)` | `3 = MemoryPhi(…)` |
| 读取 a 所依赖的版本 | `MemoryUse(3)` | `MemoryUse(1)` |

第二列和第三列都保留了合流，因为走过 `write` 确实改变了内存。可查询 a 时，只要排除对 b 的写入，两条路就都能追溯到版本 1。这正是 [MemorySSA 的查询器与别名分析](https://llvm.org/docs/MemorySSA.html#the-walker)协作的地方。查询沿着内存定义寻找可能干扰当前访问的操作，别名分析帮它跳过碰不到这次读取的写入。若中间是调用，还可以询问它的访问效果。

## 最后哪条路真的需要读

再单独运行一次 LLVM 14 的全局值编号优化（GVN），观察[变换后的 IR](../../../../../examples/traditional/results/opt-gvn.ll)。

```sh
opt-14 -passes=gvn -S comparisons/llvm/memory-join.ll -o -
```

`separate` 里已经能直接 `ret i32 7`。更有意思的是 `read_after`。它把读取放到了 `write` 块里，直接来的那条路也省下了一次读取。出口只剩这两行。

```text
%v = phi i32 [ %v.pre, %write ], [ 7, %entry ]
ret i32 %v
```

这次出现的 φ 真正选出一个 i32。它和前面的 `MemoryPhi` 回答的分别是“这次返回哪个数”和“这次读取可能受到哪些写入影响”。两个命令分别展示分析和优化结果，仅凭输出还不能断定这个版本的 GVN 在内部调用了哪一种分析。

回到 `mark`，现在可以想象另一份实现。正常退出时沿用 old，在确实写过 b 的路径上重新读取 a，再让出口选择右操作数。左边的 i 和右边的值最终都能沿边传递，右边多做的工作，是查清每条路上谁可能改动了那格内存。
