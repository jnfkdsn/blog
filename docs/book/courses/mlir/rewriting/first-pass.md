---
title: 从两种控制流开始写 MLIR Pass
description: 用同一条消除加零的规则处理 CF 和 SCF，追踪调用参数与出口值。
keywords: MlirOptMain、DialectRegistry、PassRegistration、course-direct
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 从两种控制流开始写 MLIR Pass

第八章的生成器有意忠实于源程序。写下 `x = x + 0`，它就生成一次加法。这样的实现有个好处。检查前端时，可以逐句对照语法树。等到优化时，不管赋值原来藏在哪一种语句里，只要认出同一种整数加法，就有机会把它消掉。

```text
fn update(c: bool, x: i32) -> i32 {
    if c {
        x = x + 0
        outside(x)
    }
    return x + x
}
```

我们保留了[上章的调用记录](../representation/source-to-cpu.md)，把末尾改成使用两次 `x`。输入 `true, 3` 应返回 6，外部看到一次参数为 3 的调用。输入 `false, 3` 也返回 6，但外部什么也看不见。即便两个分支交出同一个整数，也还不能丢掉这次选择。

## 两份 IR 里有同一个局部问题

先看[普通控制流](../../../../../examples/mlir/scalar-compiler/results/cf-0-input.mlir)的真分支。为便于对照，这里重命名了 SSA 值。

```mlir
^yes:
  %z = arith.constant 0 : i32
  %a = arith.addi %x, %z : i32
  %unused = func.call @outside(%a) : (i32) -> i32
  cf.br ^join(%a : i32)
```

[结构化选择](../../../../../examples/mlir/scalar-compiler/results/scf-0-input.mlir)把这段计算装进 `scf.if` 的一个区域。前三条操作相同，最后一行变成 `scf.yield %a : i32`。前者把 `%a` 送给后继块，后者交给外层操作。两处调用也都读取 `%a`。

要重新生成整个分支，必须了解两种交接方式。要把 `%a` 的**每一个使用位置**改为读取 `%x`，两份程序可以共用一次操作。第二章见过的统一操作数表示，现在决定了这段代码可以写得多小。

## 让同一工具读入两种控制流表示 {#先让工具读进两份输入}

从[实验中心](../../../../../examples/labs/index.md#mlir)取完整的 MLIR 包，进入 `examples/mlir/scalar-compiler`。按[手册](../../../../../examples/mlir/scalar-compiler/README.md)设置 `LLVM` 后执行下面的命令。复现版本为 LLVM/MLIR 20.1.8。只读时可直接对照[普通图输出](../../../../../examples/mlir/scalar-compiler/results/cf-0-direct.mlir)和[结构化输出](../../../../../examples/mlir/scalar-compiler/results/scf-0-direct.mlir)。

```sh
python3 check.py
opt=runs/build/course-opt
"$opt" results/cf-0-input.mlir
"$opt" results/scf-0-input.mlir
```

后两条命令没有选任何优化。工具需要识别输入用到的方言、解析模块并检查它。读[驱动入口](../../../../../examples/mlir/scalar-compiler/src/driver.cpp)，这里有两种彼此独立的注册。

```cpp
registerDirect();
mlir::DialectRegistry registry;
registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                mlir::scf::SCFDialect, mlir::cf::ControlFlowDialect>();
```

`MlirOptMain` 用这个注册表建立读写 IR 所需的环境。只注册前三种方言时，结构化版本照样能读入，普通图到了 `cf.cond_br` 就会失败。哪怕优化只查看加法，**输入中其余操作也得先读进来**。而 `registerDirect()` 把一个可以按名字选用的变换交给工具。保留它并不会让工具自动优化。

## 把 Pass 的作用范围定在 func.func {#把一次变换交给函数}

Pass 是由管理器调度的一次编译工作。这里将工作范围定为一个 `func.func`，在它内部递归寻找加法。

```sh
"$opt" results/cf-0-input.mlir \
  '--pass-pipeline=builtin.module(func.func(course-direct))'
```

从外到内读括号。输入是模块，管理器把 `course-direct` 交给模块里的函数。函数里嵌套着 `scf.if` 时，变换自己的遍历还可以走进区域。把中间的 `func.func(...)` 去掉，管理器就会报告这个 Pass 不能直接在模块上运行。若只把输入文件换成[增量为 1 的版本](../../../../../examples/mlir/scalar-compiler/results/cf-1-input.mlir)，管线执行成功，却应保留两条加法。

观察输出时先找调用和传值。它们都改用函数形参，末尾仍在做一次加法，真分支还留着一个零常量。**没读进来、管线不能运行、运行后没有命中**，现在各有一处可以单独试验。接下来打开 [Pass 的实现](../../../../../examples/mlir/scalar-compiler/src/replace.cpp)，看看它怎样把两个使用位置一起改对。
