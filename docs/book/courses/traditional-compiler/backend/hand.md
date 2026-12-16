---
title: 手写一个能由 C 调用的函数
description: 给跨调用的值挑一个位置，让正常返回和两次可能的溢出都把调用者的寄存器还回去。
keywords: x86-64、手写汇编、外部调用、整数溢出、宿主
updated: 2026-12-16
pageClass: compact-tables
---

# 手写一个能由 C 调用的函数

只用一个寄存器保管跨调用的值，已经足以写出一段需要认真检查的汇编。

```text
fn bridge(x: i32) -> i32 {
    var y: i32 = x + 1
    return y + outside(7)
}
```

给 x 传 5，应该向外部发送 7，最后返回 13。`outside` 是宿主提供的函数，记录收到的整数并原样返回。即使我们知道它会返回 7，也不能省掉这次调用。

## 读第一份手写汇编

下面是 [hand.s](../../../../../examples/traditional/runtime/hand.s) 的函数体。采用 GNU 汇编器的 AT&T 写法，源操作数在左，目的操作数在右。`$` 引出立即数，`%` 引出寄存器。后缀 `l` 处理 32 位，`q` 处理 64 位。

```text
hand_bridge:
    pushq %rbx
    movl %edi, %ebx
    addl $1, %ebx
    jo .Lfail
    movl $7, %edi
    call outside
    addl %ebx, %eax
    jo .Lfail
    popq %rbx
    ret
.Lfail:
    movl $2, toy_error(%rip)
    xorl %eax, %eax
    popq %rbx
    ret
```

先只看正常路径。`pushq` 保存完整的 64 位旧值。`movl` 把参数的低 32 位送到 `%ebx`，加一得到 6。现在就能放心把 `%edi` 改成 7 了。`call` 返回时，`%eax` 是 7，`%ebx` 仍为 6。下一次加法把结果直接写在返回位置上。最后 `popq` 恢复的是宿主进来时的那份旧值。

这里的顺序有实际意义。若把 `popq` 移到第二个 `addl` 前面，机器同样能把程序跑完，却把宿主碰巧留在 `%rbx` 里的数加进了结果。

## 两次加法共用一个失败出口

小语言要求有符号 32 位运算溢出时立即报错。机器的 `addl` 会留下低 32 位，并设置标志。`jo` 读取表示有符号溢出的 OF，成立时跳到 `.Lfail`。比较两个相邻输入。

| x | 第一次加法 | 调用记录 | 第二次加法 |
|---|---|---|---|
| 2147483647 | 溢出 | `[]` | 未执行 |
| 2147483646 | 得到 2147483647 | `[7]` | 溢出 |

如果只在最后看一次 OF，第一次溢出的信息可能早已被后面的指令覆盖。即使设法记住它，也已经多做了一次不该发生的调用。

我们给项目选了一套很小的报错协议。单线程宿主每次从外部进入前清空 `toy_error`。0 表示成功，1 表示下标越界，2 表示整数溢出。`toy_error(%rip)` 通过相对下一条指令的位移定位这个变量。失败时清零 `%eax` 只是约定一个确定的位模式，宿主要看错误码，不能把 0 当作正常返回值。无论在哪个加法失败，借来的寄存器和栈空间都得归还。

## 让另一份程序真正调用它

进入 [examples/traditional](../../../../../examples/traditional/README.md) 目录，使用 Linux x86-64 和 GCC。这里的 GCC 编译 C 宿主、汇编和链接我们写好的机器指令。

```sh
mkdir -p runs
gcc -DHAND_ONLY runtime/native_host.c runtime/runtime.c runtime/hand.s runtime/outside.s -o runs/hand
./runs/hand
```

```text
hand result=13 calls 7
```

[宿主](../../../../../examples/traditional/runtime/native_host.c)只凭 `extern int hand_bridge(int)` 调用函数。[运行时](../../../../../examples/traditional/runtime/runtime.c)保存错误和调用记录。[outside.s](../../../../../examples/traditional/runtime/outside.s) 进门先检查栈对齐，离开前故意改写一批调用者负责保护的寄存器。把它们都原样留着，会让错误的保存方案碰巧通过。

要把这一段推广到整门语言，难点之一是我们刚才直接替 y 选定了 `%rbx`。编译器面对一整幅控制流图，还不知道哪个值需要跨越调用。下一章先给每个值一个互不干扰的位置，把“该发射什么操作”和“哪个值值得留在寄存器里”分开解决。
