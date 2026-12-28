---
title: 方言版本与旧操作的语义升级
description: 用旧字节码恢复缺失的步幅，追踪自定义版本读写、升级钩子与验证顺序。
keywords: 版本升级、BytecodeDialectInterface、DialectVersion、upgradeFromVersion、默认语义、兼容性
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

# 方言版本与旧操作的语义升级

收到一条没有 `step` 的 `my.advance`。若它来自第一版，步数就是元素数，正确的步幅只能是 1。若它来自第二版，发件人可能漏掉了表示整行的 4。把两种输入都默认为 1，会让后一类错误悄悄通过。

## 需要保住的是哪一种含义

[第一版文件](../../../../../examples/mlir/tools/old.mlir)中的移动写成

```mlir
%a = "my.advance"(%x) {count = 2 : i32} : (i32) -> i32
```

第一版定义 $A_1(x,a)=x+a$，第二版定义 $A_2(x,a,s)=x+as$，都按 $2^{32}$ 取模。若要对任意旧程序保持这一步的意义，升级映射 U 要满足

$$
A_2(x,U(a))=A_1(x,a)\qquad\text{对所有 }x,a.
$$

保留 a，补上 `step = 1`，立刻得到等式。还可以沿原有使用关系，把每一条旧移动替换成具有相同结果的新移动。它们都是无副作用的全定义运算，不改变其他使用者看到的值。这个论证解释了为什么起点换成 17 以外的数也成立。

## 从同一份源代码构建两端

[构建文件](../../../../../examples/mlir/tools/CMakeLists.txt)用 `MY_SCHEMA=1` 和 `MY_SCHEMA=2` 分别编译 `opt1` 与 `opt2`。两端使用相同的 [ODS 声明](../../../../../examples/mlir/tools/Advance.td)，把 `step` 写成可选属性。第一版验证器禁止它，第二版验证器要求它存在且为正。两端都用属性字典保存字段，旧形状可以先被解码，随后才接受对应版本的完整验证。

[`Advance.cpp`](../../../../../examples/mlir/tools/Advance.cpp) 中的 `Wire` 实现了 `BytecodeDialectInterface`。跟着一个文件走一遍。

1. 方言初始化时安装接口。写入方言节时，`writeVersion` 在支持方言版本的格式中用 `writeVarInt(MY_SCHEMA)` 写出本方言私有的版本内容。读写双方预先约定这个内容是一项无符号整数。第 61.1 节[版本子节末尾的 `03` 或 `05`](./format.md#在方言节里找到版本记录)就来自这里。
2. 加载字节码中的相应方言时，`readVersion` 从它自己的版本记录里读出整数，放进 `Schema` 对象。不能解码就返回空指针。此时知道文件来自哪一版，还没有完成旧操作的替换。
3. 读取器在解出 IR 后调用 `upgradeFromVersion`。新工具读到旧版，遍历其中的移动，确认旧操作没有自称携带步幅，再将 1 写入。相同版本无需迁移，无法解释的版本返回失败。
4. 在本次正常整模块读取中，完成升级后再执行解析后的验证。现在第二版验证器看见的是带有步幅的操作。可在 [`BytecodeReader.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bytecode/Reader/BytecodeReader.cpp) 里从 `upgradeFromVersion` 读到 `shouldVerifyAfterParse`。

[升级后的 IR](../../../../../examples/mlir/tools/results/upgraded.mlir)中，起点为 17，步数 2，步幅 1。两个工具分别展开同一份旧字节码，折叠后都得到 19。

## 为什么旧文本不能自动升级

`opt2 old.mlir` 会直接报第二版要求正步幅。这个文本中没有声明它出自第一版，也不会经过上述字节码版本读取路径。先由 `opt1` 按旧约定读入并写出带版本的字节码，再让 `opt2` 读取，才提供了使用旧默认含义的根据。若原文件来源不明，直接拿旧工具重存同样是在猜测来源。

这里也有一个实现前提。假如旧文件用了一种新工具根本不能解码的类型，升级钩子还看不到那条操作。此时须先保留旧类型的读取能力，或由仍然认识它的工具转换。把所有兼容工作都放到最后一次遍历已经太迟。
