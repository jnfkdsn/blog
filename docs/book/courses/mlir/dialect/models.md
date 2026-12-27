---
title: 操作接口的分派与外部模型注册
description: 跟踪一次 getMaximum 调用，再在不改操作定义的情况下为它接入外部模型。
keywords: ExternalModel、attachInterface、DialectRegistry、DeclareOpInterfaceMethods、接口分派、外部模型
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 操作接口的分派与外部模型注册

[报告程序](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)对三种限幅只写了一次查询。

```cpp
if (auto b = dyn_cast<my::StaticBounds>(op))
  llvm::errs() << " bounds=[" << b.getMinimum() << "," << b.getMaximum() << "]";
else
  llvm::errs() << " bounds=unknown";
```

`op` 仍然指向原来的操作。转换成功时得到的接口句柄使程序既能找到这条操作，也能找到回答方法的实现。如果所有限幅都叫不同的名字，`b.getMaximum()` 又如何走进正确的 C++ 函数？

## 从生成代码追到实例

先看直接实现。[MyOps.td](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)中的 `StaticBounds` 声明两项返回 `int64_t` 的方法。`ClampOp` 采用 `DeclareOpInterfaceMethods<StaticBounds>`，在操作类中取得声明，具体定义放在 [MyOps.cpp](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)。

构建后从 `MyInterfaces.cpp.inc` 中的 `StaticBounds::getMaximum` 开始追。

```cpp
return getImpl()->getMaximum(getImpl(), getOperation());
```

第一个 `getImpl()` 用来查找方法入口。调用时再把实现对象和当前操作一起传进去。在 `MyInterfaces.h.inc` 的 `Model<ConcreteOp>::getMaximum` 中，能看到下一个动作。

```cpp
return (llvm::cast<ConcreteOp>(tablegen_opaque_val)).getMaximum();
```

在 `my.clamp` 上，具体类是 `ClampOp`，于是最后读到 `getUpperAttr().getInt()`。换成 `LimitOp`，最后读的是 `getBounds().getUpper()`。分派选定方法，方法再根据当前实例取数。这里没有把某条限幅的数值 7 缓存在共享的方法表里。

## 不改原操作类也能提供答案

设 `OpaqueClampOp` 的定义由别的库维护，使用它的工具却清楚它的语义。`ExternalModel` 允许额外写一个模型类。在本例中，`Bounds` 的方法接收 `Operation *`，转换为 `my::OpaqueClampOp`，再读它的属性。生成的转发路径调用模型上的方法，不要求原操作类新增同名成员。

```cpp
registry.addExtension(+[](MLIRContext *ctx, my::MyDialect *) {
  if (model != Off) my::OpaqueClampOp::attachInterface<Bounds>(*ctx);
});
```

扩展挂在方言的加载过程上。这份工具在创建相应上下文前选择策略。下面分别启动两个进程，使用第十四章原来的输入。

```sh
"$opt" ../reference/interfaces.mlir --my-model=off   --my-report --canonicalize
"$opt" ../reference/interfaces.mlir --my-model=exact --my-report --canonicalize
```

两次报告都在规范化之前产生，打印的模块则是之后的。第二次能查询到范围，最后仍然剩下 `my.opaque_clamp`。这次附加的只有范围方法。若希望通用删除算法也能处理这条操作，还要另行提供或证明它所需要的效果信息。

[MLIR 接口文档](https://mlir.llvm.org/docs/Interfaces/#external-models-for-attribute-operation-and-type-interfaces)给出这种扩展方式。它带来的工程问题很实际。一份 IR 可以在两个驱动中读写无误，但两边可调用的模型集合不同。报告优化结果时需要说明用了哪一种驱动和注册条件。
