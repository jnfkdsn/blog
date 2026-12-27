---
title: IRRewriter 的替换语义与遍历安全
description: 给出加零改写的适用域和支配证明，区分删除当前节点与清理它的生产者。
keywords: IRRewriter、replaceOp、eraseOp、WalkOrder、arith.addi
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# IRRewriter 的替换语义与遍历安全

假设要把下式右边的 `%x` 直接交给原来使用 `%a` 的位置。

```mlir
%z = arith.constant 0 : i32
%a = arith.addi %x, %z : i32
```

在 `i32` 上，普通整数加法保留低 32 位。用 $0\le x<2^{32}$ 内的整数代表这 32 位，就有 $(x+0)\bmod 2^{32}=x$。本节只考虑已定义的整数输入。常量和加法自身没有必须保留的写入或调用。返回值相同还要配上这条事实，才能解释为什么可以少执行一条操作。

<span id="让实现的入口窄于猜想"></span>

## 加零模式的类型与常量约束

[匹配函数](../../../../../examples/mlir/scalar-compiler/src/replace.cpp)写明了这次实验的范围。

```cpp
bool rightZero(arith::AddIOp op) {
  if (!op.getType().isSignlessInteger(32) ||
      op.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return false;
  auto c = op.getRhs().getDefiningOp<arith::ConstantIntOp>();
  return c && c.value() == 0;
}
```

`arith::AddIOp` 已经排除了浮点加法。进一步只看标量 `i32`，右值还要直接来自整数常量。块参数只要来自一条传零的边就能通过吗？它没有定义操作。即使所有前驱都传零，回答这个问题也要沿边搜集事实，超出了这里的局部匹配。

一条等式可以在更多地方成立。这版程序刻意保留 `0+x`、`i64` 以及带溢出标志的加法，便于检验规则到底伸到了哪里。测试中要求保留这些写法，只约束这一个实现。稍后把规范化接在后面，输出就可能变了。

## 为什么新值能到达所有旧使用

在本课函数的 SSA 控制流和结构化选择中，旧加法本来就要能读到 `%x`。因此 `%x` 的定义对加法可见。一个合法的旧使用又必须能看到加法结果。沿着这条支配关系，`%x` 也能到达那个位置。若使用者藏在更内层的普通区域里，替换也没有越过新的隔离边界。新旧类型同为 `i32`。于是位置、类型和值都能对上。

这个论证特别依赖**使用现成的操作数**。若计划用另一块里算出的等价表达式替代它，等价性本身给不出这样的路径保证。

```cpp
IRRewriter rw(fn.getContext());
fn.walk<WalkOrder::PostOrder>([&](arith::AddIOp op) {
  if (!rightZero(op))
    return;
  rw.replaceOp(op, op.getLhs());
});
```

`replaceOp` 按结果位置对应新值，改接原结果的所有使用，然后擦除原操作。这里只有一个结果。若旧操作有两个结果，就得逐个交代去处。返回以后，旧 `op` 及其结果不再可用。要发诊断、记录位置，得趁它还在时取出信息。

<span id="走到哪里-可以删到哪里"></span>

## 前序与后序遍历中的删除安全

`walk` 还在遍历操作树。后序遍历先走完子树，再回调当前操作。这时可以擦除**当前**操作。若在前序回调里擦除，遍历器还准备进入它的区域，就需要让回调明确跳过该子树。随手删掉一个尚未访问的兄弟又是另一回事。[遍历约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Visitors.h)写明了允许的修改。

常量怎么办？它是另一条操作，也可能同时给别处供值。`course-direct` 把它留在原地。加法少了一条，整段 IR 还谈不上最简。留到第十二章再看，另一种驱动为什么连这个常量也会清掉。
