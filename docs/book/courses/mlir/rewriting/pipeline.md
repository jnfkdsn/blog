---
title: Pass 注册、管线嵌套与并行边界
description: 沿 course-direct 的运行入口，决定哪些修改可以交给函数，哪些必须回到模块。
keywords: PassManager、OperationPass、PassWrapper、PassRegistration、锚点、并行调度、编译流水线
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# Pass 注册、管线嵌套与并行边界

下面这条管线中，`course-audit` 会在函数内部数加法，`course-direct` 做第九章的改写。若模块有两个函数 `f` 和 `g`，第一次检查 `g` 时，`f` 一定改完了吗？

```text
builtin.module(func.func(course-audit,course-direct,course-audit))
```

管线给出了同一函数内的先后顺序。它没有约定 `f` 和 `g` 谁先执行。即使恰好在日志里看到了一个顺序，程序也不能借用这个顺序去读旁边的函数。

## 从选项名追到运行对象

打开[直接改写](../../../../../examples/mlir/scalar-compiler/src/replace.cpp)，把视线从遍历移到包着它的类。

```cpp
struct Direct : PassWrapper<Direct, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Direct)
  StringRef getArgument() const final { return "course-direct"; }
  StringRef getDescription() const final { return "Replace unflagged i32 x + 0"; }
  void runOnOperation() override {
    if (!course::removeZeros(getOperation()))
      markAllAnalysesPreserved();
  }
};
```

`PassRegistration<Direct>` 让文本管线能按 `getArgument()` 的名字请求一个实例。`PassWrapper` 帮具体类实现类型识别和复制等样板工作。`OperationPass<func::FuncOp>` 限定了允许调度到的操作种类。管理器调用 `runOnOperation`，此时 `getOperation()` 取得这一次交给它的具体函数。返回的删除数还决定了如何处置旧分析，下一节会用到它。

## 两种嵌套有不同含义

把 `course-direct` 放进 `func.func(...)`，是在指定运行的锚点。`builtin.module` 内的这层管理器会把嵌套管线应用到匹配的直接子操作。一个模块里若另有内层模块，不能假定它会沿任意层次替你找出所有函数。想进入内层模块时需要安排相应的嵌套。

而 `fn.walk` 向下进入 `scf.if` 寻找加法，是具体算法在遍历自己收到的函数。去掉 `walk`，只枚举函数入口块里的操作，即使管线括号仍然正确，也找不到真分支中的加零。相反，把 `walk` 写得再完整也修不好一条把函数 Pass 直接挂到模块上的管线。

## 管理器可以复制实例

假设希望知道“上一个函数有多少个加法”。把计数放到 `Direct` 的成员里，下次调用就能读到吗？管理器可以复制 Pass，把不同函数交给不同线程，某个实例可能只见过其中一部分函数。这样的累计既依赖调度，也依赖实例身份。随书模式把计数器放在一次调用内部，所以每次报告的恰好是一个函数的尝试数。

[Pass 的并行约定](https://mlir.llvm.org/docs/PassManagement/)还约束对 IR 的访问。可以检查祖先，不能擅自查看兄弟操作及其内部正在变化的状态。写入范围主要在当前操作内部，可以修改当前操作自身的属性。若要到父块里插入一个兄弟函数，就超出了这个范围。若 Pass 可能创建输入中没有的方言操作，还应声明依赖，让框架有机会在并行开始前加载它们。

这就解释了第十章的私有符号改名。改名需要同时维护定义、模块符号表和其他函数的调用。把这项工作组织成模块 Pass，才有共同的范围容纳这些修改。另有需要全局信息的函数优化，可以先在模块层建立只读事实，再让函数层在事实仍有效时使用。暂时加 `--mlir-disable-threading` 能方便比对日志，不能使越界访问成为合规的 Pass。
