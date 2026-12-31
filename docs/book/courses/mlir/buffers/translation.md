---
title: 操作转换与 LLVM IR 翻译的失败边界
description: 沿一次翻译追查两次失败，判断哪些临时转换能消去，哪些还需要指定运算。
keywords: mlir-translate、LLVMTranslationDialectInterface、unrealized_conversion_cast、类型桥接、reconcile-unrealized-casts、convert-arith-to-llvm、符号扩展、零扩展、LLVM翻译
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 操作转换与 LLVM IR 翻译的失败边界

把[第 42 章展开后的标量程序](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar-cf.mlir)交给 LLVM 之前，先停在一个容易误判的位置。函数已经叫 `llvm.func`，出口也是 `llvm.return`。这时能不能生成 LLVM IR？

沿同一份输入往下走，每做完一步就运行 `mlir-translate --mlir-to-llvmir`。下面的数目统计**整个模块**里的 `builtin.unrealized_conversion_cast`，包含 `@width` 和 `@cover` 两个函数中的临时转换。[实验记录](../../../../../examples/mlir/tensor-compiler/buffers/results/translation.txt)来自 LLVM/MLIR 20.1.8。

| 依次追加的转换 | 临时转换 | 翻译结果 |
|---|---:|---|
| 先转换函数与控制流 | 9 | 读入算术常量时失败 |
| 再执行 `convert-arith-to-llvm` | 10 | 在临时类型转换处失败 |
| 再执行 `reconcile-unrealized-casts` | 0 | 得到 [LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar.ll) |

## 缺少 Arith 方言注册，为什么解析就会失败 {#输入还没读完}

第一步只用 `convert-func-to-llvm` 和 `convert-cf-to-llvm`。最先报错的函数很短，`@width` 接收一个 `index`，加一后返回。本次函数转换为它选定的入口和返回类型都是 `i64`，中间的加法仍在使用 `index`。

```mlir
llvm.func @width(%arg0: i64) -> i64 {
  %0 = builtin.unrealized_conversion_cast %arg0 : i64 to index
  %c1 = arith.constant 1 : index
  %1 = arith.addi %0, %c1 : index
  %2 = builtin.unrealized_conversion_cast %1 : index to i64
  llvm.return %2 : i64
}
```

`mlir-opt` 认识这些操作，能把它们打印出来。这次使用的翻译工具缺少解析 `arith.constant` 所需的方言注册，读到常量那行就停下了。即使换一个能读懂 Arith 的入口，仍要为加法选择目标实现。我们接着做算术转换。

## 算术转换后留下的临时类型桥接

再看[同一个函数](../../../../../examples/mlir/tensor-compiler/buffers/results/after-arith.mlir)。加法已经变成 `llvm.add`，可以直接使用入口的 `i64` 了。为什么仍然不能翻译？

```mlir
%0 = llvm.mlir.constant(1 : index) : i64
%1 = llvm.add %arg0, %0 : i64
%2 = builtin.unrealized_conversion_cast %1 : i64 to index
%3 = builtin.unrealized_conversion_cast %2 : index to i64
llvm.return %3 : i64
```

这一次能读完整份文件。翻译到 `%2` 时，工具报告 `LLVM Translation failed for operation: builtin.unrealized_conversion_cast`。沿返回值逆向追踪，`%3` 需要 `i64`，`%2` 唯一的用途就是再转回 `i64`，而 `%1` 已经有这个类型。把 `llvm.return` 直接接到 `%1`，两条临时转换就都没有用途了。

这正是[第 30 章的往返消解](../conversion/casts.md#一个可以直接接回的往返)。第一步的两条转换之间夹着一次加法，直接绕过它会丢掉加一。现在加法保留在转换链之前，[清理算法](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2759-L2776)才可以沿着相连的临时转换回溯，找到类型相符的输入。在 `@cover` 里也能找到四对这样的往返。第二步虽然多出一条临时转换，十条现在却正好组成五对。

第三步清理之后，随书驱动重新翻译，并与直接使用通用 LLVM 转换管线得到的 `scalar.ll` 逐字核对。两条路径在这份输入上得到了相同的 LLVM IR。

## 临时类型转换没有指定零扩展或符号扩展 {#输入能读-语义仍然悬空}

换成[另一份函数](../../../../../examples/mlir/tensor-compiler/buffers/inputs/bridge.mlir)。先运行刚才成功的清理步骤，再打开输出。这条转换仍在原处。

```mlir
llvm.func @bridge(%x: i32) -> i64 {
  %y = builtin.unrealized_conversion_cast %x : i32 to i64
  llvm.return %y : i64
}
```

设输入位模式全为 1。若做零扩展，结果是 4294967295。若做符号扩展，结果是 −1。这个过渡操作只连接了两个阶段要求的类型，没有替源语言选择其中一种解释。[最后一条记录](../../../../../examples/mlir/tensor-compiler/buffers/results/translation.txt)与刚才的第二次失败给出相同诊断。

这里返回者确实需要 `i64`，沿 `%y` 回溯却只能找到 `i32` 的 `%x`。若来源是有符号扩展，就应在持有该信息的转换中生成 `llvm.sext`。若来源是无符号扩展，则生成 `llvm.zext`。换一个注册列表无法替前端作出决定。

## 怎样判断管线在哪里停下

[随书驱动](../../../../../examples/mlir/tensor-compiler/buffers/check.py)先在 `mlir-opt` 里完成操作和类型变换，保留[LLVM 方言文件](../../../../../examples/mlir/tensor-compiler/buffers/results/llvm.mlir)，再让另一进程生成 [LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll)。可以沿源码区别三种报错。[命令入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ConvertToLLVMIR.cpp#L28-L50)为翻译工具注册需要认识的方言与翻译支持。若文本还读不进来，先查解析所需的方言。输入读入之后，[`ModuleTranslation::convertOperation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp#L931-L949)会按操作查找方言的 `LLVMTranslationDialectInterface`。找不到时报告缺少接口注册。找到了、调用接口仍失败，才出现上面这条 `LLVM Translation failed for operation`。此时只补注册可能仍无济于事。

面向自有方言，既可改写为工具已有翻译支持的操作，也可在保留自有操作时提供并注册相应的翻译接口。两条路都要交代语义。

即使拿到了完整的 LLVM IR，里面仍可能只有外部函数的声明。下一章有一个这样的调用。把它的实现拿掉，前面所有转换照常完成，C 程序却无法链接。
