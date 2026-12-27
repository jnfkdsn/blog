---
title: 从 LLVM 方言到可调用的共享库
description: 沿同一个汇合值走过块参数和 phi，明确谁实现宿主入口、外部符号和实际装载。
keywords: LLVM 方言、LLVM IR、mlir-translate、llc、共享库、ABI、链接、ctypes、交付检查、course-check-output
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 从 LLVM 方言到可调用的共享库

目前最远只拿到了[展开限幅后的整数程序](../../../../../examples/mlir/scalar-compiler/conversion/results/fast-converted.mlir)。其中仍有 `scf.if`，`@outside` 只有声明。即使文本里不剩一条 `my` 操作，Python 也没有可以调用的函数地址。

## 交付前检查操作和类型

[第 30 章](./closure.md)见过一个陷阱。完整转换可以成功返回，程序里却仍有表示没有换完。现在把本编译器的交付条件落实为两个检查点。

| 时刻 | 允许的操作范围 | 下一步 |
|---|---|---|
| `--course-convert` 之后 | 模块及 `func`、`scf`、`cf`、`arith` 中已注册的操作 | 将 SCF 展开为普通控制流 |
| 进入 LLVM IR 翻译前 | 模块及 LLVM 方言中已注册的操作 | 交给 `mlir-translate` |

两处都把参与传值的类型限于本例使用的 `i1` 和 `i32`。这是这套标量工具的选择。别的编译器完全可以允许 `i64` 或指针。

[CheckOutput.cpp](../../../../../examples/mlir/scalar-compiler/conversion/CheckOutput.cpp) 遍历操作，先检查它实际属于哪个方言，再检查操作数、结果以及区域中各块的参数。它还会单独读取函数签名。试想一条没有函数体的 `func.func private @f(!my.range<-4, 7>)`。没有任何入口块可以让检查器读到这项类型，只沿 SSA 值查找就会漏掉它。

可以用一对名字相近的输入检验这份判断。

```sh
python3 compiler.py inputs/same-name.toy 1 17
../runs/conversion/course-opt inputs/roundtrip.mlir --course-check-output
```

第一份程序的函数恰好叫 `unrealized_conversion_cast`，直接返回输入。[三条路径](../../../../../examples/mlir/scalar-compiler/conversion/results/handoffs.txt)都应得到 `(17, [])`。第二条命令预期失败。那里真正出现了 `builtin.unrealized_conversion_cast` 操作，和普通符号名有本质区别。对照第 30 章的消解实验，先消解完这段往返才满足交付条件。

检查通过说明接下来可以按约定处理这类表示。每个操作自己的约束、LLVM 翻译是否支持它、转换有没有改变结果，仍需分别核对。

## 跟踪最后一次外部调用的参数

在优化版本中，最后一次 `outside` 读取 `scf.if` 的结果。先做 `--convert-scf-to-cf`，在[普通控制流](../../../../../examples/mlir/scalar-compiler/conversion/results/fast-host.mlir)中定位这个参数。

```mlir
// 从真分支过来
cf.br ^bb3(%5 : i32)
// 从假分支过来
cf.br ^bb3(%2 : i32)
^bb3(%6: i32):
  cf.br ^bb4
^bb4:
  %7 = call @outside(%6) : (i32) -> i32
  return %7 : i32
```

`%6` 现在从两条入边取值。这正是第 29 章讨论的约定。再用 `--convert-to-llvm --reconcile-unrealized-casts` 转到 [LLVM 方言](../../../../../examples/mlir/scalar-compiler/conversion/results/fast-llvm.mlir)，仍然能找到带参数的块。此时操作已写成 `llvm.br` 和 `llvm.call`，文件仍是 MLIR。

真正换成 [LLVM IR](../../../../../examples/mlir/scalar-compiler/conversion/results/fast-host.ll) 的步骤是 `mlir-translate --mlir-to-llvmir`。此时在汇合块找到

```llvm
%12 = phi i32 [ %5, %10 ], [ %9, %6 ]
```

沿前驱 `%10` 来就接收第一次限幅的结果 `%5`，沿 `%6` 来就接收第二次的 `%9`。这里 `%6` 是前驱标签，不能凭编号把它与上一份文件里的整数 `%6` 当作同一对象。两条路径的来源才给出了跨表示的对应。

## 宿主入口在哪里出现

`@decide` 第一个参数是 `i1`。我们在转到 LLVM 方言**之前**加一个 `@host_decide`，宿主只传两个 `int32_t`。翻译后的定义很短。

```llvm
define i32 @host_decide(i32 %0, i32 %1) {
  %3 = icmp ne i32 %0, 0
  %4 = call i32 @decide(i1 %3, i32 %1)
  ret i32 %4
}
```

这里明确约定非零即真。若直接截取最低一位，2 就会传成假。也不能靠 Python 端写一个名为 `bool` 的类型去猜底层函数调用约定。源解释器使用同一个 `flag != 0` 入口约定。

## 目标文件还缺什么

[deliver 函数](../../../../../examples/mlir/scalar-compiler/conversion/compiler.py)用 `llc -O0 -filetype=obj -relocation-model=pic` 生成位置无关目标文件。LLVM IR 里声明了 `outside`，它的定义仍在[运行库](../../../../../examples/mlir/ir-construction/src/runtime.c)。少给这份实现，再用 `cc -shared -Wl,-z,defs` 链接，实验会停在未定义的 `outside`。这时回去注册一种新方言解决不了问题。

加入运行库后生成两份共享库。调用者分别装载，在各自的库句柄上找到 `host_decide`，声明参数和返回为 `ctypes.c_int32`。每次调用前重置记录，结束后读出条数和每项参数。两版的辅助符号同名，实验在本机 ELF 环境用 `-Bsymbolic-functions` 将库内函数引用绑定到本库的定义，避免比较时一版误调另一版。

还有一处容易让调试结果失真的细节。同一 Python 进程若两次按同一路径装库，装载器可能交回仍在使用的旧句柄。实验每次先用新的临时路径链接并装载，再把文件移到约定的 `code.so`。回归用同一目录连编上界 99、上界 100 和直接返回输入三个版本，同时保留各自的句柄。输入 `(0,120)`，它们应分别交出 99、100 和 120。若先前改过源程序，实际执行的版本也需要证据。
