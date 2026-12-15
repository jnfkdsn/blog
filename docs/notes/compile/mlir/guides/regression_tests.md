---
order: 30
title: 回归测试与证据层次
updated: 2026-11-24
---

# 回归测试与证据层次

[调试章节](./debugging)将失败缩减为带标记的乘法。修复后，把正确改写、应当保留的操作和预期错误诊断写入回归测试，便能在后续修改破坏这些行为时及时发现。

本章围绕同一个教学 Pass 设计测试，再连接转换输出、数值程序和性能证据，说明每种检查能约束什么。

## 1. 把行为写成可区分的案例

教学 Pass 的契约是：只拒绝带 my.trigger 的整数乘法，其他操作按原样接受。因此至少要区分：

| 输入 | 预期行为 | 防止哪类回归 |
|---|---|---|
| 带标记的乘法 | 明确诊断并失败 | 检查被误删或错误放行 |
| 不带标记的乘法 | 成功且仍是原来的乘法 | 条件写宽，拒绝所有乘法 |
| 带标记的加法 | 成功 | 只看属性，忘记限定操作种类 |
| 无效语法 | parser 失败 | 最小复现脚本把无关失败当成目标失败 |

最后一项检查调试判定脚本，其余测试分别覆盖工具的行为分支。

## 2. FileCheck 检查数据关系

成功用例需要同时检查乘法及其结果的使用。若误返回 x，残留死乘法仍可能让单独的操作名检查通过。

采用捕获变量连接输入、乘法结果与 return：

```text
// CHECK-LABEL: func.func @unmarked(
// CHECK-SAME: %[[X:.*]]: i32, %[[Y:.*]]: i32
// CHECK: %[[M:.*]] = arith.muli %[[X]], %[[Y]] : i32
// CHECK-NEXT: return %[[M]] : i32
```

X、Y、M 是 FileCheck 捕获的文本变量。它们跟踪打印出的 SSA 名称，使测试在名称变化后仍能检查相同的数据关系。

`CHECK-LABEL` 划分函数范围；`CHECK-NEXT` 检查相邻关系；`CHECK-NOT` 检查相邻正向检查点之间的禁止内容；DAG 适合允许顺序变化的事实。根据要验证的关系选择指令，可以减少无关打印变化带来的失败。

## 3. 验证预期诊断

错误输入可以把预期诊断放在相应操作旁：

```text
// expected-error @+1 {{teaching restriction: marked multiply is unsupported}}
%m = arith.muli %x, %y {my.trigger} : i32
```

运行工具并加 `--verify-diagnostics`，要求出现指定位置和内容的诊断。它比“随便返回一个非零码”更精确，还能发现多出来的意外诊断。

在这种测试模式下，Pass 报告预期错误，测试驱动核对诊断。诊断的内容和位置符合要求时，测试整体退出成功。

诊断文本应保留原因与关键约束，避免匹配完整绝对路径或与测试目的无关的长打印。

## 4. 用 lit 组织测试命令

lit 从测试文件的 RUN 行启动工具和 FileCheck，按配置选择可执行文件、临时目录与测试格式。例如：

```text
// RUN: %my-opt %s --my-reject-marked-mul | %FileCheck %s
```

`%s` 表示当前测试文件，`%my-opt` 是本工程配置的替换项。另一个测试直接运行 `--verify-diagnostics`，不再把所有诊断塞进同一个 FileCheck 输出。

这两个测试分别检查带标记乘法被拒绝，以及普通乘法和无关标记被接受。

需要检查失败输出时，可以使用 lit 的 not 语义，并保留编译命令的退出状态，防止管道末尾命令掩盖错误。

## 5. 编译结构与数值分别验证

转换测试检查“生成了什么 IR”，执行测试检查“在选定输入上算出了什么”。两者互相补充。

例如 [1:N 转换](../compiler/conversion/one_to_many)检查 tuple 已消失、call 变为两结果、目标 Block 有两参数；C 程序再检查加法与减法结果。只查加法会被交换性掩盖顺序错误，所以附加减法作为非对称观察。

[在线 Attention](../tutorials/kernels/online_attention)提供了一个错误递推作反例：漏乘旧分子的缩放因子，会将主例结果从 28 改成 40。参考结果因此能检出这类状态更新错误。

选择数值用例时，可以按变换的语义前提分类，分别覆盖普通输入、边界和预期失败情形。

## 6. 单元测试适合什么边界

如果错误集中在一个不依赖完整 pipeline 的 helper，例如类型 key 比较、对齐规划或分析格的 join，可以用单元测试直接检查返回值和失败分支。真实项目通常使用既有的 GoogleTest 基础设施，不必为简单文档另造框架。

[参数存储实验](../compiler/ir_definition/storage_interfaces)用 C++ 探针检查共享身份、临时数组复制、容量拒绝与冲突 body。解析和打印往返则由另一层测试覆盖。

选择测试层次时问：如果故障再次出现，哪一层能最直接、稳定地给出原因？不要为了覆盖率把一个高层语义错误拆成大量与实现耦合的 getter 测试。

## 7. 一份可维护的回归记录

对本系列的工程，记录包括固定 commit、构建配置、完整命令、输入和输出、预期退出码，以及源码/正文哈希。它们让后续修改者知道测试过的是哪份实现。

测试报告按实际执行的步骤记录：结构验证、输出检查、目标程序运行和性能测量。这样，后续维护者可以直接判断已有覆盖，并补充尚未检查的部分。

可以用一个有限练习检验自己的测试：让成功输出错误地返回原参数，看现有 FileCheck 是否失败；再把 interestingness 改成“任何失败都接受”，用语法错误证明这个判据过宽。练习应在副本中完成，不把错误规则留在正式实现中。

## 依据与实践

测试方法参考官方在线[MLIR 测试指南](https://mlir.llvm.org/getting_started/TestingGuide/)；本文使用的固定版本机制见 LLVM 20.1.8 的 [FileCheck 手册](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/llvm/docs/CommandGuide/FileCheck.rst)和[诊断基础设施](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Diagnostics.md)。

[22 工程的 tests](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/22-debug-testing/tests)保留本章检查。数值误差与计时边界继续见[数值和性能验证](./numerics_performance)。
