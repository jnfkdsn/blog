---
title: MLIR 字节码的文件头、分节与引用
description: 从实际文件头解出容器版本，再沿一条操作追踪名称、属性、类型和 SSA 值的来源。
keywords: MLIR Bytecode、PrefixVarInt、文件格式、字节码版本、序列化
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import ByteHeader from './ByteHeader.vue'
</script>

# MLIR 字节码的文件头、分节与引用

把两个工具放到不同进程时，发送方可以把 IR 打印成文本，也可以写成 MLIR 字节码。这里的“字节码”保存的是待处理的 IR。第 59 章错误合并**之前**的两条移动、函数和中间的加零，都可以原样成为编译器下一次工作的起点。运行它还需要选择变换与执行路径。

拿同一份程序写两次，仅改变输出格式版本。下面是[记录](../../../../../examples/mlir/tools/results/versions.txt)中的前 16 个字节，以十六进制显示。

```text
4d 4c ef 52   0d   4d 4c 49 52 32 30 2e 31 2e 38 00
4d 4c ef 52   0b   4d 4c 49 52 32 30 2e 31 2e 38 00
```

## 第五个字节里的 13 为什么表示版本 6

前四个字节是识别 MLIR 字节码的固定标记。后面是一个变长整数，再后面是一段以零结尾的生产者字符串，本例为 `MLIR20.1.8`。要找到字符串的起点，必须先读懂整数占几个字节。

[格式说明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/BytecodeFormat.md)用 PrefixVarInt。看第一个字节的**低位**，数连续的零。若最低位就是 1，后面没有额外字节，右移一位得到数值。因此 `0d` 表示 $(13-1)/2=6$，`0b` 表示 5。

<ByteHeader />

一个字节的七个数据位只能放到 127。再多一位，第一字节以二进制 `10` 结尾，留下六个低位数据位，下一字节存八个更高位。于是 128 可写成 `02 02`，去掉前缀后得到 $0+2\cdot 2^6$。若首字节全为零，再接八个字节保存完整的 64 位值。这里只是教读者识别编码，能编码某个数不等于工具支持那个版本。

## 重建一条操作需要哪几张表

读一条 `"my.advance"(%x) {count = 2 : i32, step = 4 : i32} : (i32) -> i32`。文本把这条操作的信息排在一行。字节码把复用的内容集中存放，下面按依赖关系读。

1. 字符串节保存可重复引用的名字。方言节把操作名按方言组织起来，读取操作记录时可用编号找到 `my.advance`。这一步还没有得到执行它的 C++ 代码。
2. 属性与类型有专门的数据和索引。`i32` 可以在多个结果和属性间共用。索引里包含编码长度及是否使用自定义编码的信息。先定位一项，再按负责它的方言解释其内容。
3. IR 节给出区域、块和操作的结构，操作数对值的引用让接收方恢复定义与使用关系。这里的 `%x` 必须重新指向表示 17 的那个结果。在另一个上下文里，它当然可以有不同的内存地址和打印名字。
4. 如果一项属性只引用一块大型数据，还需要查相应的资源记录。[下一节](./resources.md)会看到，这块数据可以在 IR 主体之外。

分节还使读取器能把一部分解析推迟到真正需要时。可在[写入器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bytecode/Writer/BytecodeWriter.cpp)中从 `writeDialectSection` 找到操作名和版本的安排，再在[读取器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bytecode/Reader/BytecodeReader.cpp)中从 `parseDialectSection` 反向追踪。观察一种新的编译制品时，先判断它在恢复哪类对象，就不会把每一个编号都解释为程序里的 SSA 值。

## 生产者字符串回答不了的问题

本组把两版方言编进两份程序，都使用同一个 MLIR 构建。它们甚至可以写出完全相同的前 16 个字节。哪一份文件中 `my.advance` 必须有 `step`，从上面这段文件头根本看不出来。这个约定保存在更靠近方言的地方。
