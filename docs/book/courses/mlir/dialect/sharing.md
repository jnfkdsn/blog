---
title: 共享表达式上的加零改写
description: 把手写规则移到 my.add，逐条追踪多个使用者和仍需保留的零常量。
keywords: OpRewritePattern、DAG、多个使用者、共享、原生约束、贪心改写
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import SharedZero from './SharedZero.vue'
</script>

# 共享表达式上的加零改写

[第十二章](../rewriting/pattern.md)用 C++ 告诉驱动，遇到右侧加零就可以换回左操作数。现在我们知道怎样定义自己的加法，也知道怎样让一个不认识新方言的算法取得语义信息。还有一条路可以把这种知识交给工具。直接写出“哪一小段图可以换成什么”，让另外一个程序生成匹配和替换代码。

先约定不同写法都必须通过的例子。这里特意让几个看起来极像的加法出现在一起。

```mlir
%z = arith.constant 0 : i32
%one = arith.constant 1 : i32
%root = my.add %x, %z : i32
%consumer = my.add %root, %one : i32
%again = my.add %root, %z : i32
%left = my.add %z, %x : i32
%unknown = my.add %x, %n : i32
return %root, %consumer, %again, %left, %unknown : i32, i32, i32, i32, i32
```

## 在有向无环图上匹配一个局部

`%root` 在 `%consumer` 和 `%again` 的左侧各出现一次，还在 `return` 中出现一次。把两个使用者分别画成从根展开的表达式树，会画出两个相同的 `%x + 0`。实际 IR 只有一个定义。多个使用者共同指向它，形成共享的有向无环图（DAG）。

<SharedZero />

我们的规则以单条 `my.add` 为匹配根。对每次执行，它交出的值和左边完全相同，操作本身又没有需要保留的作用。因此可以替换它的**所有**结果使用，多少个都行。先处理 `%again` 也没关系。出口第三项会暂时改用 `%root`，等它被消掉后再改成 `%x`。

另一方面，`%z` 也有多个使用者。匹配到某一条使用它的加法，并没有取得删除这个常量的权利。最后的 `%left` 仍需要它。若写的是把某个子表达式搬进一个使用者、同时想删除原定义的融合规则，就得另查其余使用者能否处理。只看局部树形，很容易把这两种共享混为一谈。

## 先固定一份可执行的含义

[RightZero](../../../../../examples/mlir/scalar-compiler/dialect/Patterns.cpp)的判断只认定右侧匹配常量零的情况。

```cpp
if (!matchPattern(op.getRhs(), m_Zero()))
  return failure();
rw.replaceOp(op, op.getLhs());
return success();
```

`%left` 从数学上也可以消去，但这条单向规则并不处理它。`%unknown` 的第二个参数在某次调用里可能恰好是零，匹配时没有相应常量证据。`%consumer` 的右侧为一，更不能消去。因而本题的目标十分具体，五个加法留下三个，返回的第一项和第三项都指向 `%x`，其他三项还能分辨不同计算。

[实验](../../../../../examples/mlir/scalar-compiler/dialect/inputs/patterns.mlir)返回五项就是为了让这些使用存在。若只返回第一项，驱动可能直接清理无用代码，我们也就失去了检验拒绝条件的机会。

## 改写产生新的零值后，哪些操作能再次匹配 {#右边刚变成零时}

再看[一组相互依赖的匹配](../../../../../examples/mlir/scalar-compiler/dialect/inputs/revisit.mlir)。`z` 是常量零，`a = my.add z, z`，`b = my.add x, a`，`c = my.add a, n`。三个结果一起返回。初始时 `b` 的右侧由另一条 `my.add` 定义，`m_Zero()` 在这里还看不到一个常量。消掉 `a` 以后，`b` 的右侧和 `c` 的左侧都变成了零。

形状查询的两层例子只走一遍时留下了一层。这里三种写法交给同一个贪心驱动，都能在一次 Pass 中继续消去 `b`，[只留下 `0+n`](../../../../../examples/mlir/scalar-compiler/dialect/results/revisit.mlir)。若某个使用者已经试过，替换通知能让驱动把它重新列入候选。若还没有试，它第一次见到的就是新操作数。仅凭最终 IR 分辨不了这两种先后次序。
