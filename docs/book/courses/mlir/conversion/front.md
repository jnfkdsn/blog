---
title: 从源程序的条件赋值识别限幅
description: 接回第八章的已绑定语法树与 SCF 生成器，检查哪些赋值和调用能安全归并。
keywords: 前端、AST、模式识别、scf.if、升高、my.clamp、标量编译器、编译流程
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import StageTrail from './StageTrail.vue'
</script>

# 从源程序的条件赋值识别限幅

现在要把一份源文件交给自己的编译器。源语言里没有方言名，没有范围类型，也没有限幅这个词。它只有变量、比较、赋值和函数调用。先按原来的意思读完[这个函数](../../../../../examples/mlir/scalar-compiler/conversion/inputs/decide.toy)。

```text
fn decide(c: bool, x: i32) -> i32 {
    var t: i32 = outside(x)
    if t < 0 { t = 0 }
    if t > 99 { t = 99 }
    if c {
        t = outside(t)
        if t < 0 { t = 0 }
        if t > 7 { t = 7 }
    }
    if t < 100 { return outside(t) }
    outside(404)
    return t
}
```

运行库的 `outside` 记录每次传入的数，再原样返回。输入 `(true,120)` 时先记 120，再记 99，最后记 7，返回 7。换成 `false` 时跳过中间那段，记 120、99，返回 99。无论条件怎样，最后那次 `outside(404)` 好像都没有发生的机会。我们的编译器能自己得出这个结论吗？

## 一棵树的两个用途

[编译入口](../../../../../examples/mlir/scalar-compiler/conversion/compiler.py)沿用[第八章](../representation/from-tree.md)的解析和绑定。名字已经指向声明，类型已经检查。一份树直接交给源解释器，另一条路径把树编码给 `from_tree scf`。它处理赋值产生的不同版本，并为分支选择结果。打开[刚生成的模块](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-tree.mlir)，暂时还找不到 `my.clamp`。

<StageTrail />

这里的程序故意限定在一个 `(bool,i32) -> i32` 函数，允许比较、条件、返回与外部记录。驱动拒绝循环和加法，避免在没有定义好不终止与溢出处理时把它们混进对照。工具读入可信的课程源文件。基线和优化共用生成器，解释器不读取生成的 IR。

## 从两次选择恢复一个操作

只取第一次限幅。记输入为 $x$。第一次选择的结果是 $u=(x<0\ ?\ 0:x)$，第二次是 $v=(u>99\ ?\ 99:u)$。第一项等于 $\max_s(x,0)$，第二项因此等于 $C_{0,99}(x)$。

[Recognize.cpp](../../../../../examples/mlir/scalar-compiler/conversion/Recognize.cpp) 从第二个 `scf.if` 往回找。比较必须是带符号的大于，右侧是常量。真分支交出同值常量，假分支交出比较左边的那个 SSA 值。再沿这个值找到第一项，用小于作同样检查。最后要求下界不大于上界。识别依据是定义和使用关系，变量碰巧都叫 `t` 不提供证明。

两次真分支只准有常量和 `yield`，假分支只准有 `yield`。模式只替换第二项，第一项和比较若还有别的使用者，仍可保留。随后 `--canonicalize` 再清理死去的定义。此时[两次限幅](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-high.mlir)分别写在外层与条件区域里。

## 两份不能这样归并的输入

[constant.toy](../../../../../examples/mlir/scalar-compiler/conversion/inputs/constant.toy) 比较的是 99，超过后却赋成 7。输入 120 时直接改成限到 99 就错了。[effect.toy](../../../../../examples/mlir/scalar-compiler/conversion/inputs/effect.toy) 倒是赋成 99，但分支中还调用了 `outside`。只交出正确整数仍会丢一条记录。

两份程序都能继续编译，分别留下[两次选择](../../../../../examples/mlir/scalar-compiler/conversion/results/constant-high.mlir)和[带调用的条件区域](../../../../../examples/mlir/scalar-compiler/conversion/results/effect-high.mlir)。拒绝识别一种形状，只是放弃这次利用高级语义的机会。
