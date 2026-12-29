---
title: 实验 2　条件赋值的识别与改写
description: 独立实现一项 MLIR Pass。从条件赋值得到可复用的上界，检查外部事件、原值的其他使用者与嵌套控制流，再接回自己的生成器。
outline: [2, 3]
---

# 实验 2　条件赋值的识别与改写

[实验 1](./01-generation.md#first)要让不同分支上的值在出口正确合流。现在有一个后续优化想知道，**从这个出口拿到的整数会不会超过 31？**

```text
fn cap(c: bool, x: i32) -> i32 {
    if x > 31 { x = 31 }
    return x
}
```

当条件成立时，出口收到常量 31。当条件不成立时，出口收到入口值，而通向这里的那条边已经排除了所有大于 31 的整数。把两条路径的结论合起来，返回值至多为 31。以后接上一条有溢出检查的 `+ 1`，这条上界就能派上用场。

给定的 IR 仍保留完整分支。下一项分析如果只看结果的定义，可能看见一个 `scf.if`，也可能只看见控制流图中的块参数。你要写一项可独立调用的 MLIR Pass，让这种条件赋值产生一个更容易识别的结果。**选定一种表示，说明下游如何从中读出上界，写出使改写成立的条件。** 这一项还不用实现加法或范围分析。

[下载基于 MLIR 的编译器构造与演进 · 实验 1–10 的起步包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

已有第一项的工程就继续使用。单练时，取包里的 `cases/*.mlir` 作为输入。以下命令均从 `examples/mlir/workshop` 运行，先按[手册](../README.md)设置 LLVM/MLIR 20.1.8 的路径。

## 从合流的值找回条件赋值

打开 [cap.mlir](../cases/cap.mlir)。比较使用 `%limit`，真分支交出 `%replacement`。它们是两个不同的 SSA 值。分别去看定义，两处都写着 `arith.constant 31 : i32`。

```mlir
%above = arith.cmpi sgt, %x, %limit : i32
%result = scf.if %above -> (i32) {
  %replacement = arith.constant 31 : i32
  scf.yield %replacement : i32
} else {
  scf.yield %x : i32
}
```

在纸上把这两个常量分别记为 `k` 和 `r`。用有符号整数比较，真分支的结果是 `r`，假分支的结果不超过 `k`。所以 `max(k, r)` 总是一个安全的上界。即使 `k` 和 `r` 不同，这个推理仍然成立。

但想用一个更简单的表达式**取代整个结果**，只知道上界还远远不够。例如总是返回 31，也符合 `cap` 的上界，传入 2 就能看出问题。先分别写出原程序在两段输入上的精确结果，再把你选的表示放到同样的两段上推导。条件可以取得保守一些。明确哪些等义写法暂时识别不了。

如果你的生成器使用控制流图，可以换一种入口。

```sh
mlir-opt cases/cap.mlir --convert-scf-to-cf
python3 check.py --baseline --case cap --form cf
```

此时沿出口块参数分别回到两条 `cf.br`，再向上找控制这两条路径的 `cf.cond_br`。那里才能读到比较方向。任选一种形式作为主输入。若需要预先转换表示，让关掉自己规则的对照组也执行同一段转换。

## 改变分支的哪一部分会使规则失效

这三个程序都在真分支里把 31 写回 `x`，只有 `logged` 会在写入前调用 `outside(x)`。传入 32，分别观察返回的整数和调用者记下的事件。`c` 在这里还没有参与计算。

| 程序 | 条件 | 返回 | 事件 |
| --- | --- | --- | --- |
| [cap](../cases/cap.toy) | `x > 31` | 31 | `[]` |
| [near](../cases/near.toy) | `x > 32` | 32 | `[]` |
| [logged](../cases/logged.toy) | `x > 31` | 31 | `[32]` |

`near` 只改了比较常量。若只在 31 和 33 上测试，两个程序恰好相同。把差异缩小到 32，就能问出自己的规则究竟检查了哪个常量。

`logged` 的返回值对**所有**输入都与 `cap` 相同。输入 32 时，调用记录里保存着写入前的 32。若计算返回值所需的分支可以消去，原分支中还有什么必须保留？再把输入换成 2，检查是否多出一次原本不该执行的调用。对照[使用关系](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/uses.html)与[操作效果](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/effects.html)，分别说明你替换了哪一个值、又删除了哪些操作。你可以保留无法证明安全的分支。

```sh
python3 check.py --source --case logged --at 0 32 --at 0 2
python3 check.py --baseline --case logged --at 0 32 --at 0 2
```

第二条命令打印运行目录。打开 `logged/before/actual.txt`，每行首项是返回值，后面依次是外部调用收到的整数。第一行是 `31 32`，第二行只有 `2`。如果只看第一列，少掉的那次调用就看不见了。

## 让 Pass 能够单独运行

若从这一页开始，先把 `starter` 下的三个文件复制到自己的空目录。实验 1 已有个人副本就跳过复制。

```sh
mkdir "$HOME/my-mlir" && cp starter/*.* "$HOME/my-mlir/"
```

可以用已有工具注册自己的 Pass，也可以在 [driver.cpp](../starter/driver.cpp) 的 `runOnOperation` 中实现改写。它已注册几个常用方言，通过 `func.func` 取得当前函数。构建需要开发库。

```sh
project="$HOME/my-mlir"
cmake -S "$project" -B "$project/runs/build" -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build "$project/runs/build"
"$project/runs/build/ws-opt" cases/cap.mlir \
  '--pass-pipeline=builtin.module(func.func(ws-cap))' --verify-each
python3 check.py --stage rewrite --case cap -- python3 "$project/main.py"
```

空 Pass 能正常注册、读取文件、验证并输出程序。最后一条命令会报告 `before=20 after=20 IR=same` 并以失败退出。它的两份代码都能通过 20 次行为对照。接下来要让这项 Pass 真正改变 `cap`。

实现时可以回看[函数 Pass](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/first-pass.html)与[改写的责任](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/contracts.html)。请先写出要接受的 IR 形状和最小反例，再决定从哪一个操作开始匹配。让接受的那一类可以换函数、换常量、换 SSA 编号。若借助现成的规范化，保留一次只开规范化的结果。

## 给自己的规则做对照

```sh
python3 check.py --stage rewrite -- python3 "$HOME/my-mlir/main.py"
```

使用 CF 时在 `--` 前加 `--form cf`。检查器先执行输入模块，再把这份输入交给你的命令，重新验证和编译输出模块。两次都对照源程序。除上面三个程序外，还有三份需要读 IR 才容易判断的输入。

- [cold](../cases/cold.mlir) 把界限换成负数。给出一个能区分两种整数比较的输入。
- [other](../cases/other.mlir) 在出口继续使用入口时的 `x`。找出改写前后仍依赖原值的操作。
- [guarded](../cases/guarded.mlir) 只在外层条件成立时限制上界。明确区分里层合流结果和函数返回值。在你所选的表示里，Pass 能走到这次内层赋值吗？

在运行目录中对读 `cap/before/program.mlir` 与 `cap/after/program.mlir`。`IR=changed` 表示去掉调试位置、用通用格式重印的两份 IR 有差别。**哪怕只把 SCF 展开成 CF，也能得到这个标记。** 这不足以说明上界更容易取得。请在两份 IR 上分别指给读者看，下游要检查哪些定义、边或区域才能取得同一条事实。若关掉这项规则后仍得到相同结果，再查[究竟是哪一步做了改写](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/attribution.html)。

## 从自己的源程序重新编译

```sh
python3 check.py --stage chain -- python3 "$HOME/my-mlir/main.py"
```

现在传给 Pass 的是实验 1 真正交出的模块。注意对照 `cap/emit/out/` 和 `cap/rewrite/input.mlir`。若工具在解析时就拒绝这份程序，先核对方言注册。骨架已经能读取 `memref`，采用其他方言的生成器还要让接收端认得这些操作。自己的生成器可能复用一个常量，可能在出口多传了一个不再需要的值，也可能在生成时已经选好了目标形式。最后一种情况下，仍须拿给定的分支输入单独展示你的规则。

请交付一组可从文件独立重跑的改写，附上开关这项规则的命令、正确性推导和一份新输入。新输入由你选择，让它检验一条没有被六个样例充分约束的前提。若你只做 Pass，可以在此结束。完整工程还应保留一次从源文件开始的记录，说明生成器和 Pass 在什么地方约定了彼此需要的表示。

给这个上界接上一次可能失败的加法，先从[实验 3 的方言设计](./03-dialect.md)开始。到[实验 5](./05-analysis.md)，再用上界判断是否可以取消这次检查。
