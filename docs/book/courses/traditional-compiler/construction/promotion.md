---
title: 从栈槽到 SSA 值的局部变量提升
description: 跟踪 LLVM mem2reg 如何处理同一个局部变量的读写，在真实 IR 里分清值传递、地址传递和必须保留的访问。
keywords: mem2reg、alloca、局部变量提升、PromoteMemoryToRegister、LLVM、地址逃逸
updated: 2026-12-16
pageClass: compact-tables
---

# 从栈槽到 SSA 值的局部变量提升

这门课最早的两个函数 [`shadow` 和 `update`](../frontend/source-to-function.md) 都会在条件成立时调用 `outside(7)`。一个返回原来的 x，另一个返回 7。前端分清了两次声明的身份，Clang 还给它们建了不同的栈槽。等到 LLVM 消去这些栈槽，区别又藏在哪里？

打开[提升之后的 IR](../../../../../examples/traditional/results/promoted.ll)。`shadow` 最后直接 `ret i32 %x`。`update` 却在返回前多了一条定义。

```text
%x.addr.0 = phi i32 [ 7, %if.then ], [ %x, %entry ]
ret i32 %x.addr.0
```

现在我们已经能从赋值构造这条 φ。可 [Clang 最初交出的 IR](../../../../../examples/traditional/results/original.ll) 里连“给 x 赋值”这种操作都没有了，只有往某个地址存数、从某个地址读数。要让前几章的算法派上用场，先得辨认哪一组内存访问可以当作同一个变量的读写。

## 先找地址的全部使用

把 `update` 的调用暂时拿掉，只留下[`local`](../../../../../examples/traditional/comparisons/llvm/slots.c)。下面是[提升前](../../../../../examples/traditional/results/slots-before.ll)只跟踪 `%x.addr` 的结果，省去布尔参数的存取。

```text
entry:
  %x.addr = alloca i32, align 4
  store i32 %x, i32* %x.addr, align 4
  br i1 %tobool, label %if.then, label %if.end
if.then:
  store i32 7, i32* %x.addr, align 4
  br label %if.end
if.end:
  %1 = load i32, i32* %x.addr, align 4
  ret i32 %1
```

`%x.addr` 本身早就是 SSA 值。它只定义一次。变化的是这次调用用 `alloca` 建出的那个 i32 对象。沿这根指针的所有用途看下去，只有两次直接写和一次直接读。每次访问整个对象，地址没有传到别处，访问也没有要求保留的可观察效果。这个槽的所有变化都摆在眼前。

于是可以暂时将这个**存储对象**视为一个可变的局部变量。每条 `store` 给它一个新定义，`load` 要求取得沿来路最后写入的值。`entry` 的定义是形参，`if.then` 的定义是 7。`if.end` 入口仍然要读，正好在 `if.then` 的支配边界上。所以上面的 φ 有两个输入。用它替换 `%1` 的全部使用，就可以删掉读、写和不再使用的分配。

再把 `outside(7)` 放回去。它收到的是一个整数，接触不到这个私有槽。提升后调用依旧留在真分支里。`shadow` 的真分支写的是另一个槽，原形参对应的槽始终只有一个值，所以直接返回 `%x` 即可。

<span id="哪些信息会阻止这一步"></span>

## 哪些用法会阻止栈槽提升

把真分支改为 `change(&x)`。函数声明只告诉我们它接收一个指针。若它写入 7，返回时需要读到 7。若它什么也不写，返回时应当读到原值。现在写入可能发生在函数外部，不能凭这两条控制流路径给出两个已知输入。

实际运行 `mem2reg`，在 [`address_taken` 的结果](../../../../../examples/traditional/results/slots-after.ll) 里还能找到这几条指令。

```text
%x.addr = alloca i32, align 4
store i32 %x, i32* %x.addr, align 4
; 真分支
call void @change(i32* noundef %x.addr)
; 合流处
%0 = load i32, i32* %x.addr, align 4
ret i32 %0
```

地址没有传走也未必能删。第三个函数 `observed` 只把 x 写进一个局部的 `volatile` 对象再读出，输出中 `store volatile` 和 `load volatile` 都还在。即使能算出读回来的数，删除访问本身也会改变程序要求保留的行为。

| 函数 | 给外界的是什么 | 提升后的关键结果 |
|---|---|---|
| `update` | 传给 outside 一个整数 | 保留调用，返回 φ 的结果 |
| `local` | 没有调用 | 返回 φ 的结果 |
| `address_taken` | 传给 change 一个指针 | x 的槽、调用和最后一次读都保留 |
| `observed` | 没有调用 | 保留对 y 的两次 volatile 访问 |

## 复现 LLVM 的 mem2reg

在[实验目录](../../../../../examples/traditional/README.md)用 Clang 和 LLVM 14 复现。保留名字便于对照。关闭 `-O0` 默认附加的 `optnone`，只运行指定的提升过程。

```sh
mkdir -p runs
clang-14 -S -emit-llvm -O0 -Xclang -disable-O0-optnone \
  -fno-discard-value-names comparisons/llvm/slots.c -o runs/slots.ll
opt-14 -S -passes=mem2reg -verify-each runs/slots.ll -o -
```

从 [LLVM 14 的 `isAllocaPromotable`](https://github.com/llvm/llvm-project/blob/llvmorg-14.0.0/llvm/lib/Transforms/Utils/PromoteMemoryToRegister.cpp#L60-L100) 往下读。它逐个检查地址的使用者。普通直接存取是典型情形，还有生命周期标记等特殊处理。能否通过这段检查，和更强的分析有没有可能证明某次调用无害，是两件事。

对能够提升的槽，先看有没有便宜的解法。一个写入能覆盖所有相关读取时，或访问集中在一个块中能直接确定先后时，未必需要完整的合流算法。一般情形再找定义块和有需求的活入块，利用[迭代支配边界](https://github.com/llvm/llvm-project/blob/llvmorg-14.0.0/llvm/lib/Transforms/Utils/PromoteMemoryToRegister.cpp#L572-L584)放置 φ，随后替换使用。对照[第 7 章的 `repeat`](../control-flow/loop-ssa.md#mem2reg)，n、i、x 三个槽都消失，只有沿回边变化的 i 和 x 需要合流。`mem2reg` 到这里产生的是 SSA 值，最终分配到哪个机器寄存器还有待后端决定。

## 再看最初那条减法

沿着这一阶段读到这里，可以重新翻开 [`mark` 的输出](../../../../../examples/traditional/results/edge-live.txt)。

```text
B3   v4.2 = phi [v4.1, B1] [v4.4, B4]
     addr t7.1 v0 0
     load t8.1 t7.1
     sub t9.1 v4.2 t8.1
     ret t9.1
```

左边的 `v4.2` 已经不必沿路径搜索 i 的赋值。循环头和提前退出的两条边各自把应该使用的定义写明了。右边的 `t8.1` 也只有一个定义，却依然得从 a 读一次。倘若 b 和 a 覆盖同一格，B4 的写入就能改变这个数。给地址和读出的值都取了唯一的名字，仍然没有回答两次访问之间存储有没有变。

可以让两个视图先错开一格，随后完全重合。最后的 1 是 n。两次都从 B4 到达 B3，i 都等于 1，`outside` 都只记录一次 1。

```sh
python3 -m toycc --emit ssa programs/mark.toy --memory 0,99 --run 0:1 1:1 1
python3 -m toycc --emit ssa programs/mark.toy --memory 0,99 --run 0:1 0:1 1
```

第一次写的是第二格，减法得到 `1 - 0`。第二次写入的恰好就是 a 的第一格，减法变成 `1 - 1`。保留那次 `load`，两种 SSA 都能得到这两个不同的答案。

这就是这台编译器如今交给优化器的程序。局部值的来源已经可以顺着名字查找，控制流还保留着真实的选择，数组读写和外部调用也仍在原处。接下来要利用这些关系证明[某些计算可以事先完成](../optimization/constants.md)，[某些路径可以删去](../optimization/prune.md)。删掉一条边时，连同它送进 φ 的那个输入也得一起处理。

## 独立试一段没有累加器的循环

写一个小函数，返回数组前 n 项中最后一个正数，没遇到就返回参数给定的缺省值。遇到第一个负数要立刻停止，零不改变结果。先自己决定块怎样连接，写下哪些地方需要合流，每条来路送什么。尤其留意两种退出途径。

再用 `python3 -m toycc` 的 `--emit cfg` 和 `--emit ssa` 比较自己的图和实际结果。若 φ 数量不同，把每个输入追到对应的赋值，判断差异来自分块、冗余合流还是传错了值。最后挑一组输入，让“循环中取错旧值”和“提前退出时拿错结果”能单独暴露出来。保留能说明差异的最小输入和几行 IR，试着向别人指出最早传错值的那条边。
