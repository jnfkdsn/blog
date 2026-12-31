---
title: 从源程序的条件赋值识别限幅
description: 从同一棵已绑定的语法树对照三条执行路径，跟踪两次条件赋值怎样成为一次限幅。
keywords: 编译器结构、基线、编译管线、前端、AST、模式识别、scf.if、升高、my.clamp、标量编译器、编译流程
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import CompilerMap from './CompilerMap.vue'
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

## 先编译一次 decide.toy

下载[整套 MLIR 实验](../../../../../examples/labs/index.md#mlir)，解压后进入 `examples/mlir/scalar-compiler/conversion`。按[工程手册](../../../../../examples/mlir/scalar-compiler/conversion/README.md)设好 LLVM/MLIR 20.1.8 的构建目录。第一次运行需要构建工具，已经完成前几节转换实验的读者可直接执行最后一行。

```sh
export LLVM=/absolute/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build
python3 compiler.py inputs/decide.toy 1 120
```

```text
tree = base = fast (7, [120, 99, 7])
```

这行输出同时报告三个结果。`tree` 来自直接解释，`base` 和 `fast` 来自实际装载的两份本机代码。还没安装工具链，也可以沿着[执行记录](../../../../../examples/mlir/scalar-compiler/conversion/results/execution.txt)里的前几行往下读。

## 一棵树的两个用途

[编译入口](../../../../../examples/mlir/scalar-compiler/conversion/compiler.py)沿用[第八章](../representation/from-tree.md)的解析和绑定。名字已经指向声明，类型已经检查。一份树直接交给源解释器，另一条路径把树编码给 `from_tree scf`。它处理赋值产生的不同版本，并为分支选择结果。打开[刚生成的模块](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-tree.mlir)，暂时还找不到 `my.clamp`。

<CompilerMap />

在图里切换三条路径。先找基线版与优化版从哪里分开，再找它们从哪里开始做相同的工作。两版都已经识别出限幅，只有优化版先证明末尾的比较可以换成真。此后它们分别降低、翻译和链接。[基线版的 LLVM IR](../../../../../examples/mlir/scalar-compiler/conversion/results/base-host.ll) 还有传入 404 的指令，[优化版](../../../../../examples/mlir/scalar-compiler/conversion/results/fast-host.ll)已经没有。这解释了两版执行记录相同，内部程序却可以不同。

这里的程序故意限定在一个 `(bool,i32) -> i32` 函数，允许比较、条件、返回与外部记录。驱动拒绝循环和加法，避免在没有定义好不终止与溢出处理时把它们混进对照。工具读入可信的课程源文件。基线和优化共用生成器，解释器不读取生成的 IR。

## 从两次选择恢复一个操作

先沿两版共用的那段路径走一遍。图中只跟踪 `t` 的第一次限幅。切到 SCF，找一找原来的两次赋值怎样交出同一个变量的两个新版本。

<StageTrail />

只取第一次限幅。记输入为 $x$。第一次选择的结果是 $u=(x<0\ ?\ 0:x)$，第二次是 $v=(u>99\ ?\ 99:u)$。第一项等于 $\max_s(x,0)$，第二项因此等于 $C_{0,99}(x)$。

[Recognize.cpp](../../../../../examples/mlir/scalar-compiler/conversion/Recognize.cpp) 从第二个 `scf.if` 往回找。比较必须是带符号的大于，右侧是常量。真分支交出同值常量，假分支交出比较左边的那个 SSA 值。再沿这个值找到第一项，用小于作同样检查。最后要求下界不大于上界。识别依据是定义和使用关系，变量碰巧都叫 `t` 不提供证明。

两次真分支只准有常量和 `yield`，假分支只准有 `yield`。模式只替换第二项，第一项和比较若还有别的使用者，仍可保留。随后 `--canonicalize` 再清理死去的定义。此时[两次限幅](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-high.mlir)分别写在外层与条件区域里。

## 哪些比较与赋值不能合并为限幅操作 {#两份不能这样归并的输入}

[constant.toy](../../../../../examples/mlir/scalar-compiler/conversion/inputs/constant.toy) 比较的是 99，超过后却赋成 7。输入 120 时直接改成限到 99 就错了。[effect.toy](../../../../../examples/mlir/scalar-compiler/conversion/inputs/effect.toy) 倒是赋成 99，但分支中还调用了 `outside`。只交出正确整数仍会丢一条记录。

两份程序都能继续编译，分别留下[两次选择](../../../../../examples/mlir/scalar-compiler/conversion/results/constant-high.mlir)和[带调用的条件区域](../../../../../examples/mlir/scalar-compiler/conversion/results/effect-high.mlir)。拒绝识别一种形状，只是放弃这次利用高级语义的机会。

## 此前的实验怎样接到这套编译器上

若想沿源码重走主线，先看 [compiler.py](../../../../../examples/mlir/scalar-compiler/conversion/compiler.py) 里的 `source`、`compile_source`、`deliver` 和 `observe`。第八章提供树和 SCF 生成器，第 15–21 章定义 `my.clamp` 及其范围接口，第 22–26 章的分析和改写只在优化路径启用。第 27 章的整数展开供两版共同使用。

有些机制在这份输入上很安静。`my.clamp` 的结果从一开始就是 `i32`，所以不需要第 28–30 章的范围类型物化。`@decide` 也只返回一个整数。要把此前的机制分别看清楚，可以给同一个驱动换输入。

| 想观察什么 | 选哪份输入 | 与当前编译的关系 |
|---|---|---|
| 改变类型后，谁还在要求旧的表示 | [mixed.mlir](./material.md) | 刻意保留一侧范围类型，才要为另一侧物化 |
| 一个结果何时要交付两个值 | [pair.mlir](./route.md) | 独立的二元组与标签实验，专门检查分量次序 |
| 模式失败后为什么还能生成代码 | [read.mlir](./rollback.md) | 搜索由转换驱动器内部完成，`try` 选项特意引入一条死路 |
| 限幅改由库实现，证明能否恢复 | [library.mlir](./library.md) | 另编两个比较函数，`decide` 内的 `outside` 没有这份库摘要 |

[第 33 章的表示关系](./relation.md)贯穿这些选择。先说清哪几个值应该对应、哪些调用可以从外部观察，再据此决定 `observe` 要比对什么。它没有对应一个必须执行的 Pass。

下面先跟着优化版，查清从哪一个位置开始，编译器有依据删除通向 404 的分支。
