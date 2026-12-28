---
title: 从 Pass 注册追到合并规则的正确性条件
description: 对照操作定义、生成检查和改写源码，推导混用两种步幅何时会偶然算对。
keywords: ODS、TableGen、PassRegistration、APInt、模运算、改写合法性
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import StrideError from './StrideError.vue'
</script>

# 从 Pass 注册追到合并规则的正确性条件

`--pass-pipeline` 接收的是 `my-mix`，转储里却能看到 `Combine<true>`。找到负责这个名字的代码后，第一件事是分清它能从输入的合法性中得到哪些保证。

## 哪些条件由操作定义负责

从[工具入口](../../../../../examples/mlir/tools/opt.cpp)进入 `registerAdvancePasses()`。在 [`Passes.cpp`](../../../../../examples/mlir/tools/Passes.cpp) 里，`PassRegistration<Combine<true>>` 注册了一个具体的 Pass，`getArgument()` 为它选择名字 `my-mix`，另一个实例 `Combine<false>` 对应 `my-combine`。两者沿同一条定义链寻找机会。

```cpp
Operation *producer = outer.getBase().getDefiningOp();
if (!isStaticAdvance(producer))
  return;
auto inner = cast<AdvanceOp>(producer);
```

只有当外层移动的输入直接由静态定义的 `my.advance` 产生时，才继续合并。若输入是块参数，`getDefiningOp()` 得到空指针，这条规则同样会跳过。为什么还要[确认定义的身份](./consumers.md)，到第 62 章会见到实际的反例。

读 `getBase()` 时，可以暂时离开 Pass。`AdvanceOp` 的第一个输入在 [`Advance.td`](../../../../../examples/mlir/tools/Advance.td) 中命名为 `I32:$base`。构建系统用 `-gen-op-decls` 和 `-gen-op-defs` 生成 `runs/build/Advance.h.inc`、`Advance.cpp.inc`。沿 `verifyInvariants()` 进入生成的 `verifyInvariantsImpl()`，可看到对 `count` 必须存在、属性必须是指定整数类型等约束的检查。然后才调用[手写的 `verify()`](../../../../../examples/mlir/tools/Advance.cpp)，第二版还要求 `step` 存在且大于零。

两条操作各自满足这些条件，依然可以有不同的步幅。要求整份程序中相邻操作的步幅都相同，会把原本合法的二维移动也挡在门外。应当检查的是**这一项合并从两次移动推导新位移的方法**。

## 错误规则在哪些输入上恰好成立

设第一次走 a 步，每步 s，第二次走 b 步，每步 t。以 $M=2^{32}$ 为模数。错误版本把步数相加，保留外层的 t，同时让外层直接使用初值 x。

$$
\begin{aligned}
y&=x+as+bt\pmod M,\\
y'&=x+(a+b)t\pmod M,\\
y-y'&=a(s-t)\pmod M.
\end{aligned}
$$

因此对这一次合并，正确的充要条件是 $M\mid a(s-t)$。同一步幅总是安全。不同步幅时，若第一段步数是零，两者仍然相同。更容易漏掉的是非零步数，例如 $a=-2^{31}$、$s=1$、$t=3$，差恰好是 $2^{32}$，低 32 位还是一样。

<StrideError />

这也说明为什么换很多起点可能毫无收获。差值里已经没有 x 和 b。若只在同一行来回移动，测试一万张表也看不到这处错误。

## 先统一计量单位，再相加

可以只合并同一步幅的两条操作。随书的修复保留了混合步幅的优化机会，把两段都换算成跨过的元素数。

```cpp
APInt count = displacement(inner) + displacement(outer);
outer->setOperand(0, inner.getBase());
outer->setAttr("count", b.getIntegerAttr(b.getI32Type(), count));
outer->setAttr("step", b.getI32IntegerAttr(1));
```

这里摘出第二版的正确路径。`displacement` 在固定宽度的 `APInt` 上做乘法，求和也只保留 32 位。设新步数的位模式代表 $d=(as+bt)\bmod M$，则 $x+d\cdot1$ 与原结果同余。即使把最高位为 1 的 d 打印成负数，这个证明也成立。若操作还要报告中途溢出，或者每走一步都访问内存，就不能凭最终编号相同推出整段行为相同。

外层改接初值后，内层可能还有其他使用者。实现没有修改内层的步数，也没有立即删除内层。只有后续的清理看到它没有剩余用途，又知道移动无副作用时，才可删去。在[这一份输出](../../../../../examples/mlir/tools/results/combined.mlir)里，最终从 17 前进 7 项。
