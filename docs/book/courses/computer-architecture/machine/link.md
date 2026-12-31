---
title: 从汇编、重定位到可装入的程序
description: 对读两个目标文件与链接结果，解释一条合法的占位指令为什么还不能执行原程序。
keywords: 汇编、伪指令、反汇编、ELF、重定位、R_RISCV_JAL、链接、机器码、映像
updated: 2026-12-31
pageClass: compact-tables
---

# 从汇编、重定位到可装入的程序

手写一个把输入减一再返回的小程序，只要八个字节。

```asm
addi a0, a0, -1
ret
```

第一条取 I 型立即数 `fff`，rs1 和 rd 都是 `01010`，funct3 是 `000`，主操作码是 `0010011`。合起来为 `fff50513`。第二行是伪指令。在本机的指令配置下，汇编器将它写成 `jalr zero, 0(ra)`，编码为 `00008067`。用零寄存器接收链接地址，相当于丢弃它。

[手写映像](../../../../../examples/computer-architecture/processor/images/hand.json)把入口写成十进制 4096，代码从该地址开始依次放 `13 05 f5 ff 67 80 00 00`。a0 初值为 7，ra 由装入环境设为 `0x1800`。运行 `python3 machine.py hand`，可以检查第一条提交将 x10 改成 6，第二条只改变 PC。

## 一个暂时还不知道位置的函数

长一点的程序会用名字指出跳转目标。[调用方](../../../../../examples/computer-architecture/processor/images/nested.s)里有一句 `jal ra, twice`，而 [twice](../../../../../examples/computer-architecture/processor/images/twice.s) 定义在另一个文件里。汇编器单独处理调用方，只能确定需要 J 型跳转、目的寄存器为 x1。它不知道最终的位移。

看[两份目标文件及链接结果](../../../../../examples/computer-architecture/processor/results/nested.txt)。在第一个文件的代码段内，偏移为十六进制 c 的地方有两行信息。

```text
 c: ef 00 00 00   jal ra, 0xc
    0000000c: R_RISCV_JAL twice
```

按指令字解出来，位移正好为零。如果就这样运行，它会反复跳到自身。下面那行是给链接器的**重定位记录**。它要求链接器在这个位置，按 J 型的规则，填入指向符号 twice 的位移。处理器看不见这条记录。

## 链接器怎样填入调用目标的偏移 {#链接器填进的数}

把两个代码段按这个顺序排在一起，从 `0x1000` 开始。第一段有九个字，共 36 字节，第二段的 twice 就在 `0x1024`。调用处移到 `0x100c`。

[该重定位的计算](https://riscv-non-isa.github.io/riscv-elf-psabi-doc/)用符号地址加附加值，再减去要修补的位置。本例附加值为零，`0x1024 − 0x100c = 0x18`，即十进制 24。

按上一节的 J 型接法填入 24，保留 rd 和操作码，就得到 `ef 00 80 01`。从最终反汇编可以独立读回同一个目标。若交换文件顺序，函数的相对位置变了，原来的立即数也要重算。

## 重建链接映像并装入教学处理器 {#进到实验机之前}

实验包已经附上链接结果。需要自己改汇编时，在[工程目录](../../../../../examples/computer-architecture/processor/MACHINE.md)执行以下命令，用 LLVM 14 重建一份。

```sh
python3 tools/link.py images/nested.s images/twice.s \
    --state images/nested.json --out nested-local.json
python3 machine.py nested-local.json
```

链接工具只新建文件。若已有 `nested-local.json`，请在两条命令中换用同一个新文件名。

工具保留输入参数和初始数据，重新取得链接后的入口和代码。它只接受本实验能装入的简单布局。把目标文件的头部、符号表或重定位表一起抄到指令内存里，取回的前四个字节就已经错了。

最后还要检查机器会不会执行这些字。比如 `00151513` 是合法的 `slli a0, a0, 1`，在 RV32I 上可以把整数左移一位。教学机没有实现它。普通装入会拒绝这样的程序。`--probe` 允许把指令交给机器观察 `outside_subset`，这只说明超出了本机的十条指令。区分文件是否链接完成、指令是否有定义、这台机器是否支持它，可以把三种完全不同的失败定位在正确的位置。
