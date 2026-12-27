---
title: index 的目标位宽与外部调用约定
description: 编译一行原样返回，分别检查上层签名、LLVM 方言位宽与宿主接口的承诺。
keywords: index、LLVMTypeConverter、index-bitwidth、数据布局、ABI、目标位宽
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# index 的目标位宽与外部调用约定

一个函数只把输入交还给调用者。它没有任何算术，换一种类型转换策略，外部调用者需要准备的数据却会改变。

```mlir
func.func @pass(%n: index) -> index {
  return %n : index
}
```

在我们的 `LowerTypes` 里，`index` 走恒等规则，留给下一站。现在把[这个模块](../../../../../examples/mlir/scalar-compiler/conversion/inputs/index.mlir)单独交给 LLVM 20.1.8 的 `mlir-opt`。

```sh
mlir-opt inputs/index.mlir --convert-func-to-llvm
mlir-opt inputs/index.mlir --convert-func-to-llvm='index-bitwidth=32'
```

在随书环境，第一次得到 [`llvm.func @pass(%arg0: i64) -> i64`](../../../../../examples/mlir/scalar-compiler/conversion/results/index64.mlir)，第二次得到 [`llvm.func @pass(%arg0: i32) -> i32`](../../../../../examples/mlir/scalar-compiler/conversion/results/index32.mlir)。函数体都只有一条 `llvm.return`。写进签名的位宽也出现在入口和返回，任意一处仍用原类型都接不起来。

## 数据布局和降低选项怎样决定 index 位宽

`index` 用于索引计算。单看刚才的程序，看不出它将对应多少位整数。向 LLVM 降低时要查采用的数据布局和降低选项。本次默认配置给了 64 位，显式选项改变了选择。把一个选项换成 32 并没有同时换掉机器、指针宽度和所有运行库。要解释具体构建，可以从 [LowerToLLVMOptions 的初始化](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/LLVMCommon/LoweringOptions.cpp)追到传给类型转换器的设置。

这个变化也影响可表示的值。若调用者需要区分非负的 1 与 $2^{32}+1$，只传低 32 位，它们就已经变成同一个输入。一个只看这 32 位的函数，无论内部怎样扩展都不可能恢复两者的差别。位宽选择必须和允许传入的索引范围一起考虑。

## 从 IR 签名走到宿主

这两份输出只证明了转换后函数写的整数宽度。调用时用哪些寄存器、是否要求调用方先扩展小整数、符号怎样链接，还要看具体目标和调用约定。拿到两份打印文本，不能由此声称已经在两种平台上实际调用过。

这也决定了后面实验的取舍。第 34 章固定宿主，把布尔条件约定为一个 32 位整数，由包装层显式比较是否为零，再把 `i1` 交给内部函数。这样一来，可以分别验证调用者送来的数、内部收到的条件和实际发生的外部调用。至于数组维度、步长与指针怎样一起穿过函数边界，等到有了内存对象的表示再展开。
