---
title: 转换目标与操作合法性
description: 把两个都能展开的限幅交给同一个后端，区分方言定义、合法目标和注册的改写。
keywords: Dialect Conversion、lowering、ConversionTarget、静态合法性、动态合法性、递归合法性、my.clamp
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 转换目标与操作合法性

到第 26 章，编译器已经能利用限幅的上下界删除一些比较。剩下的限幅怎么办？对分析器很有用的 `my.clamp`，下游只认识整数运算的工具可能连读都读不进来。

这种交接通常称为 **lowering**。在这一站，我们希望把限幅交给 `arith`，保留函数、调用和控制流。先试两个连在一起的限幅。

```mlir
func.func @two(%x: i32) -> i32 {
  %a = my.clamp %x bounds(-4, 7) : i32
  %b = "my.opaque_clamp"(%a) <{lower = 0 : i32, upper = 5 : i32}>
       : (i32) -> i32
  return %b : i32
}
```

第二种写法来自方言课。它也是注册过的操作，给它整数 7 会得到 5。第 15–21 章的 `--my-expand` 能把两种操作都展开。换用本章的 `--course-convert`，对同一份[输入](../../../../../examples/mlir/scalar-compiler/conversion/inputs/target.mlir)会得到下面的错误。

```text
failed to legalize operation 'my.opaque_clamp'
```

一个操作能通过自身的 verifier，只说明它在原语言里写得合规。还得问下一个阶段接不接受它，当前工具又有没有办法把它改写成别人接受的形式。

## 哪些操作可以原样交接

在 MLIR 的方言转换框架里，`ConversionTarget` 负责回答第一件事。下面摘取[工具](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp)的几项声明，暂时只看普通路径。

```cpp
target.addLegalOp<ModuleOp>();
target.addLegalDialect<arith::ArithDialect>();
target.addIllegalOp<my::ClampOp>();
target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp fn) {
  return types.isSignatureLegal(fn.getFunctionType())
      && types.isLegal(&fn.getBody());
});
```

前两行是静态许可。遇到 `arith.maxsi`，驱动器就能留下它。第三行把 `my.clamp` 列为必须消除的操作。这里先省略了工具对 `arith.select` 更具体的动态判断。[第 30 章](./closure.md)会用一份能区分这两种政策的输入解释原因。

本例没有给整个 `my` 方言定性，`my.opaque_clamp` 也没有单独声明，所以对这项目标而言它的状态是**未知**。注册方言、给整个方言声明合法、只给其中某个操作声明合法，影响范围各不相同。

最后一条是动态判断。两个同名的 `func.func` 可以有不同的结论。`@two` 接收和返回的都是 `i32`，入口块也只有一个 `i32` 参数，满足本例的类型约定。若改用第 28 章的范围类型，函数头就需要重写。

## 合法函数里能否有非法操作

仔细看动态判断的第二项。传给类型转换器的 `Region` 检查覆盖各块的**参数类型**。它没有替我们检查块内的每条运算。因而 `@two` 这个容器合格，里面的第一条限幅仍然必须处理。

正常遍历会继续进入函数。如果另加一条 `target.markOpRecursivelyLegal<func::FuncOp>()`，则通过上述判断的函数连同内部一起被接受。试运行中两条限幅都会留下，连第一个模式都没尝试。递归合法性适合把约定由别处编译的部分整个交出去。若下游会打开这些函数逐条翻译，就不能如此承诺。

到这里，`my.clamp` 已经被点名要求消除，仍然没有任何一行代码告诉编译器怎么做。下一步才轮到改写模式。
