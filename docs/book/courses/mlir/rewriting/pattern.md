---
title: 改写模式的匹配、替换与通知
description: 把加零规则交给 PatternRewriter，沿一次使用链更新理解驱动需要收到哪些消息。
keywords: OpRewritePattern、matchAndRewrite、notifyMatchFailure、PatternRewriter
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 改写模式的匹配、替换与通知

第九章把找加法和删加法的代码放在同一段遍历中。一旦有第二种规则，顺序就值得考虑。假如规则甲消掉一个加法，规则乙恰好需要两个相同的输入，原来不匹配的乙现在可能用得上。

```mlir
%a = arith.addi %x, %zero : i32
%r = arith.addi %a, %x : i32
```

甲把 `%a` 的使用改成 `%x`，乙此时能在 `%r` 的定义处看见 `x+x`。若上一次经过那里时乙已经试过一次，谁来安排它再试？

## 把一个局部决定写成模式

MLIR 把这样的局部决定放进改写模式（rewrite pattern），把在哪里尝试、失败后接着试谁、成功后哪些位置值得重看交给驱动。先交给它一条模式。[随书实现](../../../../../examples/mlir/scalar-compiler/src/pattern.cpp)复用第九章完全相同的判断函数。

```cpp
struct RemoveZero : OpRewritePattern<arith::AddIOp> {
  explicit RemoveZero(MLIRContext *ctx) : OpRewritePattern(ctx, 1) {}
  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rw) const override {
    if (!course::rightZero(op))
      return rw.notifyMatchFailure(op, "expected an unflagged i32 add with RHS zero");
    rw.replaceOp(op, op.getLhs());
    return success();
  }
};
```

`arith::AddIOp` 指定根操作。驱动可以在分派前就排除 `func.return` 等操作。构造函数中的 1 是这个模式的优先级依据，等到有两条规则竞争同一个根时再用它。真正决定能否替换的依然是 `rightZero`。它不需要知道还有哪些模式。

`notifyMatchFailure` 返回失败，也给感兴趣的监听者一条理由。对 `x+1` 不匹配是正常现象，驱动还可以尝试别的模式。若遇到不支持的输入就在这里向用户报告编译错误，许多完全合法的程序都会被拒绝。

## 失败时要保留什么

设一条较复杂的模式先造出常量，再看第二个操作数，发现类型不合就直接 `return failure()`。假如驱动把这次尝试视作“什么也没做”，新常量却已经出现在块里。下一条模式看到的程序和驱动记住的状态对不上。普通贪心改写没有承诺替失败的尝试恢复整份 IR。

所以在第一次修改之前，就要完成本次匹配所需的检查。成功时确实要更新、替换或删除根。对原封不动的根不断报告成功，可能让驱动一直以为本轮有进展。这份[模式契约](https://mlir.llvm.org/docs/PatternRewriter/)在后来讨论终止性时还会用到。

## 使用同一个改写器

`replaceOp` 这个名字很熟悉。区别在于，驱动把它正在观察的 `PatternRewriter` 交给了模式。替换导致的操作数修改、旧根删除等信息可以通过它送回驱动。若在函数体里另建一个 `IRRewriter` 或直接调用裸的 `erase`，同一份 IR 也许碰巧改对了，驱动却可能仍准备访问已删除的对象。

对原地改动也一样。第十章把 `return` 的输入换成差值时，用 `modifyOpInPlace` 包住设置操作数的动作。改写器由此能确定一次原地修改的边界。通知能够帮助安排重查，至于重查后实际发生了什么，还要看驱动在模式之外会做哪些工作。
