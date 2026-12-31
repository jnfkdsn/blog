---
title: 从 C++ 到 C API，谁拥有这段 IR
description: 沿模块、块与 SSA 使用关系分清管理生存期的包含边和读取数据的使用边。
keywords: C API、对象寿命、对象生命周期、MlirModule、MlirOperation、所有权、借用、上下文
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

# 从 C++ 到 C API，谁拥有这段 IR

调试第 59 章的编译器时，我们用文件交换程序。现在想直接在进程里修改它。比如把展开后的位移 7 改成 8，立即再跑一次常量折叠。对持有这段程序的编辑器而言，一个只装了指针的句柄就能代表整份文档。

只需取[展开后的文件](../../../../../examples/mlir/tools/results/expanded.mlir)。这里的加法是第 59 章正确合并的产物。下面的修改是编辑输入，要使结果从 24 变为 25。

```mlir
func.func @lookup() -> i32 {
  %x = arith.constant 17 : i32
  %d = arith.constant 7 : i32
  %r = arith.addi %x, %d : i32
  return %r : i32
}
```

## IR 中的包含关系与使用关系 {#同一批操作组成两种关系}

沿包含关系，模块里放着函数，函数的区域里有块，块里依次放着两条常量、一条加法和一条返回。销毁模块会递归销毁它包含的操作。

沿使用关系，加法读取两个常量的结果，返回又读取加法的结果。若删除加法，两个常量仍由块持有。若提前删除第二条常量，加法却找不到自己要读的定义。**判断谁负责销毁时看包含关系，判断现在能否删除时还要看值被谁使用。**

在 [C++ 入口](../../../../../examples/mlir/tools/edit.cpp)，`parseSourceFile<ModuleOp>` 返回的 `OwningOpRef<ModuleOp>` 管理模块。查得的 `func::FuncOp`、`arith::AddIOp` 是访问现有操作的轻量对象。复制一个 `AddIOp` 不会在块里插入第二条加法。`MLIRContext` 还持有类型、属性等共享对象，所以把上下文声明在模块之前，让它在模块之后析构。

## C 接口保留了什么

C 程序不需要实例化 C++ 模板。它把句柄传给导出的函数。取一次模块与取它所代表的操作，看起来都只是接收一个返回值。

```c
MlirModule m = mlirModuleCreateParse(ctx, source);
MlirOperation top = mlirModuleGetOperation(m);
MlirBlock body = mlirModuleGetBody(m);
MlirOperation f = mlirBlockGetFirstOperation(body);
```

这里假定解析成功且模块有函数。第一行把新模块交给调用者。第二行允许把同一个模块当操作交给验证器与 Pass 管理器。后两行沿树往下借用。对照 [C 接口实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/CAPI/IR/IR.cpp) 中的 `wrap` 与 `unwrap`，可以看到获取已有对象的函数并未克隆相应子树。

因此收尾只需要一次 `mlirModuleDestroy(m)`，随后就不能通过 `top`、`body`、`f` 继续访问这棵树。哪怕有另一份保存了相同指针的 C 结构体，模块也不会为它多活一轮。若要独立保存整个模块，可以趁它还有效时克隆顶层操作，在同一上下文中另行管理副本。若只克隆一条加法，克隆出来的操作仍可能引用原块的两个常量。

## 从 C API 的函数约定判断对象所有权 {#对照函数的契约}

[`mlir-c/IR.h`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir-c/IR.h) 分别说明了创建、取得、转移和销毁的责任。[C API 约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/CAPI.md)中的 `Create`、`Get`、`Owned` 能帮助读者定位需要细读的接口。真正要问的是一次调用前后谁有权销毁对象。

有时这个对象还不是操作。`mlirOperationPrint` 把文本分段交给回调，每段是地址和长度。随书 [C 入口](../../../../../examples/mlir/tools/edit.c)在回调里按长度写出，不要求每段以零结尾，也不把地址存到打印结束后再读。借用关系同样决定了读一个字符串的有效时间。
