---
title: 操作转换与 LLVM IR 翻译的失败边界
description: 分别留下未转换的算术与未消除的类型桥接，辨认读入失败和缺少翻译实现的诊断。
keywords: mlir-translate、LLVMTranslationDialectInterface、unrealized_conversion_cast、reconcile-unrealized-casts
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 操作转换与 LLVM IR 翻译的失败边界

LLVM 方言的函数仍是 MLIR 操作。函数体中出现 `llvm.return`，并不能说明其中每一项都已有 LLVM IR 的含义。做两个故意停在半途的实验，两者都不能得到目标模块，却需要不同的修正。

## 输入还没读完

对 `@cover` 所在的模块，只做函数和控制流到 LLVM 方言的转换，留下算术。`mlir-opt` 能打印它。再把文本送入本实验固定的 `mlir-translate --mlir-to-llvmir`，得到的[第一条诊断](../../../../../examples/mlir/tensor-compiler/buffers/results/translation.txt)说找不到用于解析 `arith.constant` 的方言。

这是这个翻译工具在这次读入时缺少相应注册。认识 `arith` 的另一个工具可以读进来，但即便让解析成功，仍需要决定算术如何表示在目标中。这里已有现成的算术到 LLVM 方言的转换，补做它就能沿原路径继续。

## 输入能读，语义仍然悬空

这次只用两个工具都认识的名字。试着[翻译这个函数](../../../../../examples/mlir/tensor-compiler/buffers/inputs/bridge.mlir)。

```mlir
llvm.func @bridge(%x: i32) -> i64 {
  %y = builtin.unrealized_conversion_cast %x : i32 to i64
  llvm.return %y : i64
}
```

设输入位模式全为 1。若做零扩展，结果是 4294967295。若做符号扩展，结果是 −1。这个过渡操作只连接了两个阶段要求的类型，没有替源语言选择其中一种解释。[第二条诊断](../../../../../examples/mlir/tensor-compiler/buffers/results/translation.txt)指出操作的 LLVM 翻译失败。此时解析成功，缺少的是能落实到 LLVM 的操作含义。

`reconcile-unrealized-casts` 可以消掉一条最终又回到原类型、满足消除条件的转换链。这里返回者确实需要 `i64`。若来源是有符号扩展，就应在持有该信息的转换中生成 `llvm.sext`。若来源是无符号扩展，则生成 `llvm.zext`。换一个注册列表无法替前端作出决定。

## 怎样判断管线在哪里停下

[随书驱动](../../../../../examples/mlir/tensor-compiler/buffers/check.py)先在 `mlir-opt` 里完成操作和类型变换，保留[LLVM 方言文件](../../../../../examples/mlir/tensor-compiler/buffers/results/llvm.mlir)，再让另一进程生成 [LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll)。可以沿源码区别三种报错。[命令入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ConvertToLLVMIR.cpp#L28-L50)为翻译工具注册需要认识的方言与翻译支持。若文本还读不进来，先查解析所需的方言。输入读入之后，[`ModuleTranslation::convertOperation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp#L931-L949)会按操作查找方言的 `LLVMTranslationDialectInterface`。找不到时报告缺少接口注册。找到了、调用接口仍失败，才出现上面这条 `LLVM Translation failed for operation`。此时只补注册可能仍无济于事。

面向自有方言，既可改写为工具已有翻译支持的操作，也可在保留自有操作时提供并注册相应的翻译接口。两条路都要交代语义。

即使拿到了完整的 LLVM IR，里面仍可能只有外部函数的声明。下一章有一个这样的调用。把它的实现拿掉，前面所有转换照常完成，C 程序却无法链接。
