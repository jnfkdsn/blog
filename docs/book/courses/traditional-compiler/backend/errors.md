---
title: 从地址检查到跨函数错误返回
description: 让一次写入在取址、右侧运算和嵌套调用中分别失败，沿汇编查清哪一步必须停止。
keywords: 越界、地址计算、符号扩展、错误传播、嵌套调用
updated: 2026-12-16
pageClass: compact-tables
---

# 从地址检查到跨函数错误返回

先看宿主观察到的三行记录。每次都从只有一个元素 41 的数组出发。

| 下标 i | 输入 x | 结果 | 调用记录 | 数组 |
|---|---:|---|---|---|
| 1 | 5 | 越界 | `[]` | `[41]` |
| 0 | 2147483646 | 溢出 | `[7]` | `[41]` |
| 0 | 5 | 13 | `[7]` | `[13]` |

这是[同一份函数](../../../../../examples/traditional/programs/backend.toy)的三次执行。

```text
fn edge(a: [i32], i: i32, x: i32) -> i32 {
    a[i] = bridge(x)
    return a[i]
}
```

第一行要阻止调用，第二行已经允许调用，却还得阻止写入。要让机器也能停在这两个不同的位置，得把一条赋值里的三件事分开。

## 检查左边的位置

源程序里只写了一个 a。SSA 里的 `addr t0.1 v0 v1` 用视图 `v0` 和下标 `v1` 求地址。按第 18 章的约定把视图拆开，[机器指令表](../../../../../examples/traditional/results/backend-scan.txt)中就出现了四个要跨过调用的量。

```text
addr   t0.1 v0 v0.len v1
invoke t1.1 bridge v2
store  t0.1 t1.1
addr   t2.1 v0 v0.len v1
```

第一次算出的地址 `t0.1` 得留到写入。返回表达式又要取址一次，所以起点、长度、下标也得留下来。四者当中，地址的区间 `[2,6)` 最早结束，另外三个都到点 8。按[线性扫描的替换规则](./scan.md)，地址拿到了唯一能跨调用的 `%rbx`，其余三个留在槽里。

于是[默认汇编](../../../../../examples/traditional/results/backend-scan-asm.txt)中，a 的起点、长度、i 分别在 `%rbp` 下方偏移 16、24、32 字节的位置。

```text
movl -32(%rbp), %eax
cmpl -24(%rbp), %eax
jae .L.edge.bounds
movq -16(%rbp), %r11
leaq (%r11,%rax,4), %rax
movq %rax, %rbx
```

这里没有单独判断 `i < 0`。`jae` 按**无符号**比较判断是否大于或等于。我们约定长度是 0 到 2147483647 之间的整数。非负下标按无符号解释时数值不变。负下标按无符号解释时至少为 2147483648，一定越过合法范围。于是一次比较同时挡住了两端。长度为零，任何下标都会走向失败。

为什么计算地址时可以用完整的 `%rax`？在 x86-64 上写 `%eax` 会将高 32 位清零。通过检查的下标一定非负，正好可以用这个零扩展的值。`leaq` 只计算 `base + 4 × i`，没有取出那个地址里的元素。宿主仍须提供真实有效、足够长而且在调用期间不会失效的数组。这里检查的是相对于视图长度的下标。

## 让地址跨过右侧调用

算出的地址随后写入 `%rbx`。从此刻到真正写入数组，还隔着一次对 `bridge` 的调用。调用自己的生成函数，也必须遵守同样的寄存器规则。此处允许依赖 `%rbx` 在返回后保持原值。

```text
movq %r10, %rdi
call toy_fn_bridge
cmpl $0, toy_error(%rip)
jne .L.edge.done
movq %rax, %r10
movq %rbx, %r11
movl %r10d, %eax
movl %eax, (%r11)
```

`bridge` 自己恰巧也借用了 `%rbx`。它压入的是 edge 刚放进去的地址，随后才把寄存器改作保存 `x+1`。当它弹栈返回时，这个地址重新出现在 edge 面前。两层都用了同一个寄存器，同时还各有一份应该归还的旧值。

## 错误沿着调用链往回走

取第二行的 x。第一次加法得到 2147483647，`outside(7)` 已经执行，第二次加法才溢出。`bridge` 将错误码置为 2，从自己的尾声返回。调用指令从机器角度已经结束，源语言里的右侧求值却没有成功。

所以 `call` 之后先检查 `toy_error`。非零就直接去 edge 的尾声，既不写数组也不执行后面的读取。若把错误码放到写入之后才检查，即使最后仍然报告溢出，宿主的 41 也已经丢了。

只有最外层宿主在一次新调用前清零错误状态。每个内部调用者都负责在失败时继续返回。这套协议适用于这里单线程、没有重入的实验。多线程共享一个错误位置会相互干扰。允许失败后在函数内恢复，或要求退栈时执行清理动作，也需要更丰富的控制流。

```sh
python3 -m toycc.native programs/backend.toy --entry edge --memory 41 --run 0:1 1 5
python3 -m toycc.native programs/backend.toy --entry edge --memory 41 --run 0:1 0 2147483646
python3 -m toycc.native programs/backend.toy --entry edge --memory 41 --run 0:1 0 5
```

[运行器](../../../../../examples/traditional/toycc/native.py)每次从同一份初始缓冲区开始。`0:1` 表示从下标 0 开始、长度为 1 的视图。它把两种 SSA、开关优化与三种位置安排生成的机器函数逐一交给同样的输入。早期的 [write 和 sum](../optimization/diagnosis.md) 也纳入了[整组对照](../../../../../examples/traditional/tests/test_backend.py)。

## 哪一次读取可以完全省去

打开优化，再看[同一份 edge 的两种结果](../../../../../examples/traditional/results/backend-choices.txt)。成功路径只剩下四个机器操作。

```text
addr   t0.1 v0 v0.len v1
invoke t1.1 bridge v2
store  t0.1 t1.1
ret    t1.1
```

调用可能失败，所以仍要在调用前检查下标，在调用成功后才写入。可是只要走到了 `store`，写入的就是 `t1.1`。紧跟着读取同一位置，中间没有别的写入，便可直接返回它。四个原本跨调用的量只剩下 `t0.1`。起点、长度与下标都在第一次取址后用完了。

这时栈槽还有两个。回到位置表的第 0 点，四个参数分量要同时接收，却只有两个可分配寄存器。**跨调用只剩一个值，不能推出整个函数只需一个位置。**

到这里，生成文件中已经有一条 `call toy_fn_bridge`。它只写了一个名字。处理器最终拿到的是哪几个字节，要到汇编和链接之后才能回答。
