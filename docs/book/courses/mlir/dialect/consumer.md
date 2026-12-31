---
title: 用范围上界消除比较，错误接口会怎样
description: 用 99 和 100 两个端点区分保守近似、缺失的接口与错误承诺。
keywords: 上界、保守近似、比较消除、可靠性、slt、StaticBounds、反例
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import BoundProof from './BoundProof.vue'
</script>

# 用范围上界消除比较，错误接口会怎样

现在可以完成第十五章开头的优化了。假设左边取值 $v$，右边是编译时已知的 i32 整数 $k$。若查询给出的有符号上界是 $U$，有

$$
v\le U,\qquad U<k\quad\Longrightarrow\quad v<k.
$$

第一个前提由方言或外部模型负责，第二个由比较优化自己检查。若 $U=k$，没有足够依据。即便实际上所有输入都只产生比 $k$ 小的结果，只要目前知道的仅仅是这个闭上界，就仍要保留比较。

## 把证明写进匹配条件

[Prove](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)只处理标量 i32 上的 `arith.cmpi slt`。它从左操作数找定义，从右操作数取整数常量。找不到定义、定义没有范围接口、右边不是目标常量或上界太大，都让原比较留下来。满足条件时，替换的是比较的 i1 结果。

```cpp
auto b = dyn_cast_or_null<my::StaticBounds>(def);
if (!rhs || !b || b.getMaximum() >= rhs.value()) return;
rw.setInsertionPoint(cmp);
rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 1, 1);
```

如果忘了检查谓词，`-1 < 100` 的有符号结论就可能被误用到无符号比较上。若只检查 `U <= k` 而漏掉严格性，错误又会出现在另一个地方。下面固定这段消费者的代码不动，只更换提供上界的一方。

<BoundProof />

## 同一次错误替换的两种可能原因

[两个函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/bounds.mlir)的输入都是 i32，右边都为 100，左边都由 `my.opaque_clamp` 定义。`@known` 把上端定为 99，`@border` 定为 100。运行下列命令，先不做任何其他优化。

```sh
"$opt" inputs/bounds.mlir --my-model=exact --my-use-bound
```

[无模型](../../../../../examples/mlir/scalar-compiler/dialect/results/off.mlir)留下两次比较。[准确模型](../../../../../examples/mlir/scalar-compiler/dialect/results/exact.mlir)只把第一处改成真。[故意报错上界的模型](../../../../../examples/mlir/scalar-compiler/dialect/results/wrong.mlir)把这两个非单点闭区间的上端都减了 1，于是第二处也改成了真。三份 IR 全能通过验证。查看最后一种输出时，单看 `arith.constant true` 无从判断究竟是优化误用了正确的上界，还是模型根本没给出正确的数。要同时看查询结果和判定条件。

## 为什么执行限幅不能依赖待验证的接口 {#执行时用另一份依据}

这里有个很容易破坏实验的细节。若接下来的代码生成也拿接口报告的上界去执行限幅，模型的谎言就会同时改变两个环节。[展开代码](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp)直接读取原始属性，按有符号最大与最小值实现限幅。比较结果零扩展到 i32，便于由普通 C 调用。每一条路径再与输入属性规定的数学结果核对。

[24 次实调](../../../../../examples/mlir/scalar-compiler/dialect/results/comparisons.txt)中，错误模型在 `@border(100)` 和 `@border(101)` 上交出了 1，正确值为 0。缺少模型的版本只是多做了工作。若模型如实把 99 的上界放宽成 100，也只会失去一次优化机会。对区间近似而言，宁可保留某些不可能的值，不能排除真实可达的值。

当前做法还不能沿着一个块参数找到所有可能的来源。接下来把 `my.scope` 的出口接到比较上，就能看见只问生产者的局限。
