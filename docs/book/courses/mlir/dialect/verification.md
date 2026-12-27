---
title: 构造器与验证器在何时拒绝非法 IR
description: 比较三处错误的诊断，再让构造器和未注册的解析器各接收一次逆序边界。
keywords: OpBuilder、OperationState、verifyInvariants、hasVerifier、emitOpError、操作验证
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 构造器与验证器在何时拒绝非法 IR

把界限写成 9 和 7，会在哪一步报错？从 C++ 直接构造一次最容易看出来。[Probe.cpp](../../../../../examples/mlir/scalar-compiler/dialect/Probe.cpp) 在一个块上建好 i32 参数 `x`，设置好插入点，再做下面两件事。

```cpp
auto op = b.create<my::ClampOp>(loc, x, b.getI32IntegerAttr(9),
                                b.getI32IntegerAttr(7));
bool ok = succeeded(verify(op));
```

`create` 返回了一个能访问两个属性的操作对象。第二句才报告 `requires lower <= upper`。生成的 `build` 把操作数、属性和结果类型填入 `OperationState`，这里连结果类型都能由固定的 i32 约束补上。能收齐这些信息，已经足够分配对象。两个参数的大小关系仍需另查。

## 从一条诊断倒推检查位置

在实验目录运行 `../runs/dialect/dialect/my-probe` 会有意产生一次错误。再看[由文本进入的失败记录](../../../../../examples/mlir/scalar-compiler/dialect/results/rejected.txt)。下面三次只需追到首次失败的位置。

| 输入中的改动 | 先失败的检查 | 此时能下什么结论 |
|---|---|---|
| 把 `bounds(` 写成 `bounds[` | 生成的简写解析器期待左圆括号 | 还没有按这份格式读完操作 |
| 用通用形式把 `lower` 写成 `9 : i64` | 操作定义要求 32 位整数属性 | 不应该拿宽度不同的整数做同宽比较 |
| 两个属性都是 i32，取 9、7 | `ClampOp::verify` | 字段各自合法，组合违反约定 |

这也是自定义验证函数能放心读 `getLowerAttr()` 的原因。对于正常的验证入口，结构性 Trait 先检查操作形状，生成的约束检查必需字段和类型。无需等待子区域的 Trait、接口检查与操作自己的 `verify` 在区域内部的递归检查之前完成。依赖子操作已经合法的条件还要再晚一层，第十八章会看到具体例子。不要拿手工调用一次成员函数 `op.verify()` 代替整套 `mlir::verify`。[ODS 的验证次序](https://mlir.llvm.org/docs/DefiningDialects/Operations/#verification-order)给出了各类检查可以依赖的前提。

## 同一段文本，换一份注册表

```mlir
func.func @bad(%x: i32) {
  "my.clamp"(%x) <{lower = 9 : i32, upper = 7 : i32}> : (i32) -> i32
  return
}
```

普通 `mlir-opt --allow-unregistered-dialect` 可以读写它。引号、操作数和类型签名给出了通用结构，工具仍可以检查诸如 `%x` 是否有定义。它没有这里的 `ClampOp`，也就没有执行那条大小检查。带方言的 `course-opt` 读同样的字节会报错。[实验脚本](../../../../../examples/mlir/scalar-compiler/dialect/check.py)把这两次运行放在了一起。

还有一种错误完全能通过上述检查。假如我们在展开时不小心用了无符号最小值，生成的 IR 很可能也合法。为此，实验把[实际展开](../../../../../examples/mlir/scalar-compiler/dialect/results/apply.mlir)继续编到 CPU，检查最小整数、区间内部、两端和区间外的[返回值](../../../../../examples/mlir/scalar-compiler/dialect/results/execution.txt)。验证器负责排除定义里不允许的程序。合法程序是否被正确实现，还要回到限幅公式来判断。
