---
title: 用 FileCheck 和调用记录验证改写
description: 让结构断言抓住接错的值，让调用者识别只丢了事件的错误程序。
keywords: FileCheck、CHECK-NOT、回归测试、差分测试、可观察行为
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 用 FileCheck 和调用记录验证改写

工具成功退出，`@twice` 里只剩一条加法。下面两份输出都能通过 MLIR 的结构验证，也都满足“只剩一条”。

```mlir
%r = arith.addi %x, %x : i32
```

```mlir
%r = arith.addi %x, %z : i32
```

第二种会让 `twice(3)` 返回 3。测试需要指明**剩下的操作接到了哪个值**。

## 把同一个定义的身份写进检查

运行 [zeros.mlir](../../../../../examples/mlir/scalar-compiler/tests/zeros.mlir) 中的第一组检查。输入和检查指令共用一个文件。Shell 中开启 `pipefail` 可以让管道前端的错误也传出来。

```sh
set -o pipefail
runs/build/course-opt tests/zeros.mlir \
  '--pass-pipeline=builtin.module(func.func(course-direct))' |
  "$LLVM/bin/FileCheck" tests/zeros.mlir
```

```text
// CHECK-LABEL: func.func @twice(
// CHECK-SAME: [[X:%[a-zA-Z0-9_]+]]: i32
// CHECK-NOT: arith.addi
// CHECK: [[R:%[a-zA-Z0-9_]+]] = arith.addi [[X]], [[X]] : i32
// CHECK-NOT: arith.addi
// CHECK: return [[R]] : i32
```

`CHECK-LABEL` 划出函数边界，`CHECK-SAME` 继续在同一行捕获一个形参名。两个 `[[X]]` 要求匹配到刚才记下的同一串字符。若打印器把形参从 `%x` 改成 `%arg0`，检查仍然成立。这里函数短小、没有嵌套重名，才便于从文字判断引用。FileCheck 自己不解析 SSA。

每个 `CHECK-NOT` 只管相邻正检查之间的那段文本。前一处禁止目标加法之前还有加法，后一处禁止到返回之间还有加法。零常量能否留下则没有规定。`@many` 又给 `%a` 添了一个使用者，`@boundary` 用 `CHECK-DAG` 捕获三个常量，允许它们以不同次序出现。后面四条加法和返回值则逐项核对。把 `0+x` 错改为 `x+x`，操作数类型、标志和加法数都不变，新检查依然能指出左输入不对。可以把一个 `[[X]]` 改成另一段确定不会出现的名字，再从失败位置读回实际输入。参见 [MLIR 测试指南](https://mlir.llvm.org/docs/TestingGuide/)。

## 编译器有权改变文本，调用者要看到什么

回到 `update`。[检查程序](../../../../../examples/mlir/scalar-compiler/check.py)从源程序重建两份 IR。每份都留下原程序、直接改写、模式改写三个正常版本。再从直接改写结果中只删掉 `call @outside`。调用的返回值没人用，这个修改能通过验证。

将 `c` 的两个取值分别与 −12 到 12 的整数配对。令 $k$ 为 0 或 1，分别测试加零和加一。若 `c` 为真，令 $y=x+k$，否则 $y=x$。返回值应是 $2y$。事件表在真侧应为 $[y]$，假侧为 $[]$。先用树解释器核对这条预期，再把四份 IR 都编译到 CPU。

| 每份程序的 50 次调用 | 返回值不同 | 返回值或事件不同 |
|---|---:|---:|
| 原程序、直接改写、模式改写，各自 | 0 | 0 |
| 删去调用 | 0 | 25 |

[四组记录](../../../../../examples/mlir/scalar-compiler/results/updates.txt)里，普通控制流和结构化版本都得到这张表。加一也相同，尽管规则完全不该命中它。若只测返回值，错误程序在四组里会全数过关。

这批小输入便于捕捉丢调用和接错值。真正覆盖所有普通 `i32` 值的是上一节的等式。反过来，等式也不能担保 C++ 实现改对了每一处使用。进到下一章，连“复制一段已经正确的代码”也需要独立检查输入的来源。
