---
title: 目标文件、符号与重定位
description: 一条 call 的位移在目标文件里全为零。沿符号和重定位记录，亲手算出链接后的四个字节。
keywords: ELF、目标文件、重定位、链接、PLT32、符号表
updated: 2026-12-16
pageClass: compact-tables
---

# 目标文件、符号与重定位

```text
51: e8 00 00 00 00    call 56
```

这条指令在 `bridge` 里面。它明明应该调用另一个函数，反汇编却显示目标是紧接着的下一条指令。若真的从这里运行，`outside` 根本没有机会收到 7。

打开文件的另一张表，还能找到一条与它有关的记录。

```text
52: R_X86_64_PLT32  outside-0x4
```

地址差了一字节，记录中还多出一个负四。这两个数字足以把整条调用拼回来。

## 分开编译两边

进入 `examples/traditional`。先只生成两个目标文件。宿主交给 GCC 编译，`backend.toy` 交给我们自己的编译器。`gcc -c runs/module.s` 根据扩展名调用汇编器。

```sh
mkdir -p runs
python3 -m toycc --emit asm programs/backend.toy -o runs/module.s
gcc -c runs/module.s -o runs/module.o
gcc -c runtime/native_host.c -o runs/host.o
readelf -WS runs/module.o
readelf -Ws runs/module.o
readelf -Wr runs/module.o
objdump -dr runs/module.o
```

下文数字取自[本次保存的结果](../../../../../examples/traditional/results/backend-elf.txt)，用的是 Linux x86-64、GCC 11.4 和 GNU Binutils 2.38。反汇编中的地址与机器字节按十六进制读。换个工具链或让前面一个函数少生成几条指令，偏移都可能改变。

ELF 可重定位文件把不同用途的内容分成节。`.text` 放代码，`.symtab` 记录符号，`.rela.text` 记下哪些代码字段还需要调整。省略无关列，`module.o` 的符号表里有

```text
值                 大小  类型    绑定    节    名字
0000000000000033     74  FUNC    GLOBAL   1    toy_fn_bridge
0000000000000000      0  NOTYPE  GLOBAL  UND   outside
0000000000000000      0  NOTYPE  GLOBAL  UND   toy_error
```

节号 1 在这里对应 `.text`。`toy_fn_bridge` 已经在这个节里有了定义，开头距节首 `0x33`，大小一栏的 74 却是十进制字节数。`outside` 还没有定义。`UND` 表示要由其他地方提供，值栏的零不能当成函数地址。到 `host.o` 的符号表里去看，`toy_fn_bridge` 自己又成了别人等待提供的符号。

## 位移字段从哪里开始

`e8` 是这条近调用的操作码，后面四字节存放有符号相对位移。处理器把位移加到**下一条指令的地址**。所以操作码在 `0x51`，待填字段从 `0x52` 开始，下一条指令在 `0x56`。反汇编工具先按文件里现有的四个零解码，自然得到目标 `0x56`。

[ELF 的重定位记录](https://gabi.xinuos.com/elf/06-reloc.html)要告诉链接器改哪里、涉及什么符号、怎样计算。这里使用带显式加数的 RELA 形式。`R_X86_64_PLT32` 的[计算式](https://lafibre.info/images/doc/202402_intel_application_binary_interface.pdf#page=74)是 `L + A − P`。P 为待填字段的地址，A 为加数，L 为相应过程链接表入口的地址。过程链接表（PLT）可为运行时才确定的调用目标提供一处跳转入口。

对这一份可执行文件，链接器已经能直接绑定 `outside`，最终使用函数本身作为目标。设这个目标地址为 D。我们希望写进字段的是

```text
D − 下一条指令地址
= D − (P + 4)
= D + (−4) − P
```

于是那个负四就有了来历。它把重定位计算的参照点从字段开头挪到了字段结尾。若字段后面还有立即数，下一条指令会更远。回头看同份记录里 `toy_error - 8` 的那条存储，它的四字节位移后面还跟着四字节立即数。

## 用最终字节独立验算

把剩下的定义交给链接器。为便于观察，这次显式生成非 PIE 主程序。先不加 `outside.s`，链接会报告缺少 `outside`。要保留可运行结果，执行下面的完整命令。

```sh
gcc -c runtime/runtime.c -o runs/runtime.o
gcc -no-pie runs/host.o runs/module.o runs/runtime.o \
    runtime/hand.s runtime/probe.s runtime/outside.s -o runs/demo
objdump -d runs/demo
```

本次链接后读到

```text
401572: e8 7b 05 00 00    call 401af2 <outside>
401577: 49 89 c2          mov  %rax,%r10
```

下一条指令在 `0x401577`，目标在 `0x401af2`。相减得到 `0x57b`。小端序将低字节放在低地址，正好是 `7b 05 00 00`。直接按记录算，`0x401af2 − 4 − 0x401573` 也得到同一个值。

从头到尾，调用者只写了一个名字。汇编器知道在机器码里给它留多大位置，链接器知道两边最后隔多远，处理器执行时只需把已经填好的位移加到下一条指令地址上。
