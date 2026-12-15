---
order: 40
title: IRDL 中的定义与约束求值
updated: 2026-11-24
---

# IRDL 中的定义与约束求值

[ODS](../../compiler/ir_definition/op_definition)把声明翻译成C++，再把操作实现编译进工具。如果某个工具希望在运行时加载结构定义，可以把“定义操作这件事”本身写成IR。IRDL就是这样一层表示：其程序描述方言、类型、属性与操作的约束。

本章定义一个只接受i32的my.add，观察加载前后的区别，再说明这些结构约束为何还不足以让编译器把它当成算术加法。

## 1. 定义程序与被定义的程序

定义文件包含：

```text
module {
  irdl.dialect @my {
    irdl.operation @add {
      %i = irdl.is i32
      irdl.operands(lhs: %i, rhs: %i)
      irdl.results(result: %i)
    }
  }
}
```

它规定 my.add 接收两个 i32 输入、产生一个 i32 结果。`%i` 保存 i32 类型约束，后面的定义通过引用它约束操作的输入和结果。

另一个输入文件才是待编译程序：

```text
func.func @sum(%a: i32, %b: i32) -> i32 {
  %r = "my.add"(%a, %b) : (i32, i32) -> i32
  return %r : i32
}
```

两个文件都使用MLIR语法，却处在不同层次：前者定义结构规则，后者声明符合这些规则的操作实例。把两者分清，就不会误以为执行irdl.is会在目标程序里生成整数计算。

## 2. 加载与检查的实际过程

固定mlir-opt通过`--irdl-file=definition.mlir`加载定义，在Context中建立动态方言和操作。随后读取generic形式的my.add，并按定义检查输入/结果。

原来的i32程序能够打印往返。把函数参数、操作输入和结果都改为f32，普通函数结构仍然一致，但IRDL验证报告：

```text
expected 'i32' but got 'f32'
```

验证器从已加载的定义中取得 i32 约束，因此能报告这个错误。若只允许 unregistered dialect，工具缺少这项定义，也就缺少相应的类型检查。

## 3. 约束值的共享关系

irdl.is表达固定类型；更一般的约束还可以使用any_of、all_of、base、parametric等。关键不只是“某个输入属于某个集合”，还包括多个位置是否共享同一个约束变量。

例如，把同一个 any_of(f32,f64) 结果用于两个 operand 和 result，会要求三者在一次验证中选择一致的类型：要么全为 f32，要么全为 f64。

这种 SSA 共享把类型间关系写入定义 IR，便于生成和分析。[IRDL 定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/IRDL/IR/IRDL.td)说明了这些约束的求值关系。

## 4. 结构定义没有自动产生计算语义

名称my.add只是名字。本例没有声明Pure效果，没有fold，也没有lowering。即使结果无人使用，canonicalize之后这个动态操作仍然保留，因为编译器没有足够信息证明删除安全。

因此，仅加载上述定义不会自动得到：

```text
my.add → arith.addi → LLVM → 可执行函数
```

结构 schema 提供识别和验证操作的依据。要继续完成编译，还需要规定操作的计算语义，提供对应变换，以及分析所需的接口和效果信息。

[插件](../../guides/plugins)则可以加载完整原生C++实现。两者都属于扩展工具的方法，但一个主要加载声明约束，另一个可以携带Pass、接口和其他原生行为；应根据实际任务选择。

## 依据与实践

固定来源：[IRDLOps](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/IRDL/IR/IRDLOps.td)、[动态加载测试](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir/test/Dialect/IRDL)。[在线参考](https://mlir.llvm.org/docs/Dialects/IRDL/)用于查询操作类别。

[25 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/25-domain-extensions)包含定义文件、成功/错误类型及未使用操作保留的对照；没有伪造my.add的执行实现。有限练习：把定义改为i64，在不改函数IR时预测哪项约束失败，再同步修改输入。
