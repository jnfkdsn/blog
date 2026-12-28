---
title: 兼容性矩阵与自定义字节码编码
description: 改变格式版本、方言版本和读取者，区分容器可解码、方言可升级与计算等价。
keywords: 字节码兼容性、emit-bytecode-version、readAttribute、writeAttribute、向后兼容
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import WireTable from './WireTable.vue'
</script>

# 兼容性矩阵与自定义字节码编码

接收方说“只支持上一版”。一种可能是读取器只能处理旧的文件结构，另一种可能是它只认识旧的移动语义。两种情况的处理办法不同。

## 固定工具链，交叉读写

两端都用 [MLIR 20.1.8](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir) 构建，把第一版的[一步移动](../../../../../examples/mlir/tools/old.mlir)与第二版的[两步移动](../../../../../examples/mlir/tools/results/small.mlir)分别写出。第三行只改变第二版写出时的 `--emit-bytecode-version`。

<WireTable />

同为格式 6，第一版工具能读第一行，却拒绝第二行。把新制品改写成格式 5，仍然得到 `unsupported my schema 2 for reader 1`。这说明接收方已经读到了方言版本，而且缺少处理它的约定。再要求本构建写出格式 7，写入方直接拒绝，连交给读取方的文件都还没有。

图中的 19 和 24 属于两个不同的输入程序。判断升级有没有改变结果要沿同一行横读。这里没有安装一份历史 LLVM 来模拟旧工具，更不能据此承诺任意两版 LLVM 都能交换文件。

## 格式 0 还能告诉新工具多少信息

保持第一版方言和 `old.mlir` 都不变，再让 `opt1` 分别写成格式 1 和格式 0。两份文件都能成功写出，旧工具读回也都得到 19。`opt2` 读格式 1 仍得 19，读格式 0 却报告缺少正步幅，和直接读旧文本时一样。

答案在[格式常量](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Bytecode/Encoding.h) `kDialectVersioning = 1`。格式 0 能存下这条操作，但[写入器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bytecode/Writer/BytecodeWriter.cpp)写过方言名编号就继续处理下一个方言，没有调用 `writeVersion`。接收方因而缺少触发升级的记录。旧工具本来就按步幅 1 解释这个操作，新工具却不能在缺少依据时替它补字段。

所以两种版本有一层具体的依赖。外层格式得有位置存放方言版本，方言升级协议才能生效。把外层版本调低，有时反而丢掉了兼容所需的信息。

## 如果旧工具也要接收新程序

对于单次纯移动，可以把新步数 a 与步幅 s 预先相乘，保留低 32 位，写成旧步数 $a'=as\bmod 2^{32}$。于是对每个起点，旧操作得到相同编号。这个翻译会丢掉原本分别走了几步、每步多远的信息。若接收方还要据此选择访存方案，必须明确它需要的究竟是最终编号，还是原先的多维结构。

当前实现没有这条降级路径。特意让旧工具遇到新版本就拒绝，避免漏看 `step` 后仍交付一个类型正确的数。版本号声明了解释方式，是否有相应转换还取决于工具本身。

## 自定义版本和自定义字段编码

随书方言自己写了版本内容。至于 `count` 和 `step`，它们都是内建整数属性，无需发明新的整数编码。若再定义一种紧凑的多维步幅属性，就会面对另一项选择。

看 [`BytecodeWriter.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bytecode/Writer/BytecodeWriter.cpp) 中写属性与类型的分支。对这里讨论的不可变属性，写入器会尝试配置的写出回调和方言接口的 `writeAttribute`。若没有选用自定义二进制编码，就使用文本形式，并把编码选择记入索引。读取时，标为自定义的一项需要相应的解释，不能靠输出时另有文本退路，就假定未知的二进制负载也能读懂。

例如约定标签 1 表示一个有符号步幅，标签 2 表示先写维数、再逐维写步幅。读标签 1 的旧代码没有足够信息把标签 2 的第一项当步幅。新读者则可以同时保留两条分支。只有当旧语义保证原来的单个数表示一维，才有理由把它恢复成长度 1 的向量。这是一个编码设计例子，随书实现只为版本号自定义了读写。

重读这张[实测表](../../../../../examples/mlir/tools/results/versions.txt)，可以把“兼容”说得更精确。文件结构要能读，各项编码要能还原，旧操作要能迁移，最后还有一个消费者要理解恢复出来的操作。下一章换掉同一程序里的注册组件，专门检查最后这一步。
