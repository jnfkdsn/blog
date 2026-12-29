---
title: 实验 4　跨函数传播失败与 CPU 交付
description: 编译带辅助函数的程序，用单独链接的调用者观察状态、结果槽和失败前的事件。保留一条没有内联的调用路径。
outline: [2, 3]
---

# 实验 4　跨函数传播失败与 CPU 交付

[上一项](./03-dialect.md)让一次加法能够失败。这次加法发生在另一个函数里。即使被调函数知道应该停止，调用者又怎样得知自己也不能继续？

下面先看最终要接通的调用。动手时，可以把两条边界分开调试。4A 先让 C 程序调用一个自己编译的函数。4B 保持 C 接口不变，再让被调函数把结果或失败传回调用点。4C 检查转换能拒绝什么，并交付完整的基线。

```text
fn lift(x: i32) -> i32 {
    if x > 31 { x = 31 }
    return x + 1
}

fn step(c: bool, x: i32) -> i32 {
    outside(3)
    if c { x = lift(x) } else { x = x + 1 }
    return outside(x)
}
```

[下载编译器构造与演进实验包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

从 `examples/mlir/workshop` 运行 `python3 scalar.py --source`，解释器会对[同一份源文件](../checked/step.toy)做三次调用。

| `c` | `x` | 结果 | 按次序收到的事件 |
|---|---:|---|---|
| 真 | 2147483647 | 32 | 3，32 |
| 假 | 2147483647 | 溢出 | 3 |
| 假 | 2147483646 | 2147483647 | 3，2147483647 |

第一行走进 `lift`，它先把输入限制为 31。第二行在 `step` 自己的加法处失败。第三行恰好交出最大整数。若拿这个数充当失败标志，最后一行就无法交付。

## 失败从被调函数返回时，谁接着执行

在 [callee.toy](../checked/callee.toy) 中，`step` 一个字也没改。`lift` 把限制上界的那一行换成了 `outside(x)`。选择真分支，再传入最大整数。记录器先收到 3，进入 `lift` 后又收到最大整数。加法失败，`step` 末尾的 `outside` 没有发生。这次调用的完整记录恰好是 `[3, 2147483647]`，与表中第三行完全一样。

图里的调用者在执行前把结果槽填成 503。状态 0 表示正常返回，状态 1 表示溢出。切换两个参数，看看日志相同时，调用者还能从哪里分辨两次执行。

<!-- figure: CheckedTrace -->

```sh
python3 scalar.py --case callee --source --at 1 2147483647
python3 scalar.py --case twice --source --at 1 2147483646
python3 scalar.py --case step --tree
```

[twice.toy](../checked/twice.toy) 还会在同一条路径上调用同一个辅助函数两次。请先判断第一次调用的结果有没有交给下一次，再追第二次失败时要离开哪些函数。检查绑定树时留意 `step` 的声明 0 是布尔条件，`lift` 的声明 0 是整数。函数定义的先后也不能用来识别入口。

**本项交付一份关闭专用优化也能独立执行的编译器。** 你来决定内部签名与失败出口。至少保留一版未内联的真实调用，在调用点两侧同时标出正常结果和失败的去向。若把一个函数的返回改成多项，记得回查声明、每一处返回和所有调用者。最后从生成的 LLVM IR 或目标文件中确认这条调用仍然存在。

## 先检验接收结果的 C 程序

无论内部选择了什么表示，目标文件都向[独立宿主](../host/checked.c)提供同一个入口。

```c
int32_t ws_scalar(int32_t flag, int32_t x, int32_t *out);
```

`flag` 是 0 或 1。成功返回状态 0，把结果写入 `*out`。溢出返回状态 1，保留槽内原值。事件由宿主提供的 `int32_t outside(int32_t)` 记录。每次调用前清空日志。当前程序只有标量，越界和数组留到下一阶段。

在实现编译器前，先运行一个[故意写错的目标](../host/probe.c)。它总是记录 `x` 并报告溢出。选[这份程序](../checked/before.toy)的最大输入，恰好应该发生这两件事。两条命令只改了源程序完全不用的 `flag`。

```sh
mkdir -p runs
cc -std=c11 -c host/probe.c -o runs/probe.o
python3 scalar.py --object runs/probe.o --case before --at 0 2147483647
python3 scalar.py --object runs/probe.o --case before --at 1 2147483647
```

第一次显示 `object=2`。同一对参数各试一次槽初值 −177 和 503。第二条检查应失败，最后看到的三个数是 `1 -177 2147483647`。状态与事件都对。错误藏在中间，调用者交进来的 503 变成了 −177。若只用第一个初值，错误就被掩盖了。两次观察核对的是返回后的内容，无法排除中途写过又恢复的实现。

## 由自己的编译器交付目标文件

### 4A　单函数的受检加法与原生调用

还是用刚才试过宿主的 `before`。函数体只有 `return outside(x) + 1`。先让实验 3 的受检操作在这里真正参与计算。这个程序要调用给定的外部记录器，还不用约定两个用户函数之间怎样传递失败。

按[标量接口](../SCALAR.md)接入 `stage=scalar`、`mode=baseline`。把这一份模块转换到可翻译的 LLVM 方言，用 LLVM/MLIR 20.1.8 生成 Linux x86-64 可重定位目标。由你的目标定义 `ws_scalar`，不要再链接实验 1 那个总是成功的适配器。返回目标文件和一份能由你注册的工具读回的中间模块。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 scalar.py --stage baseline --case before --at 1 2147483646 --at 1 2147483647 --opt "$opt" -- python3 "$project/main.py"
```

一次编译，四次调用。打开记录目录里的 `before/baseline/actual.txt`，按顺序应该看到

```text
0 2147483647 2147483646
0 2147483647 2147483646
1 -177 2147483647
1 503 2147483647
```

前两行用计算结果覆盖了两种槽初值，后两行分别保留了它们。四行都只有一次事件。换成实验 3 的 [after](../checked/after.toy)，用同一条命令只改 `--case after`。如果溢出时仍有事件，先查加法与 `outside` 的执行次序。此时还没有跨用户函数的传播问题。

若已经手动编出了 `before` 的目标，可以先把上面探针命令里的 `runs/probe.o` 换成自己的文件，用 `--object` 单独检查调用。它绕过生成器和模块重读，最后要让上面的 `--stage baseline` 也跑通。

### 4B　让失败跨过一次真实调用

保持宿主和入口约定不变，接入辅助函数。沿用刚才的 `project` 和 `opt`，先在同一个入口里对照两份 `lift`，再让同一个函数被调用两次。

```sh
python3 scalar.py --stage baseline --case step --opt "$opt" -- python3 "$project/main.py"
python3 scalar.py --stage baseline --case callee --opt "$opt" -- python3 "$project/main.py"
python3 scalar.py --stage baseline --case twice --at 1 2147483646 --opt "$opt" -- python3 "$project/main.py"
```

固定 `x = 2147483647`。对 `callee`，条件为假时只收到 3，条件为真时先收到 3，再收到最大整数。两条路都溢出。若假分支正确，真分支却在这两个事件后多出一次记录，请从 `lift` 的失败出口查到 `step` 的调用点。是哪条边仍然允许执行最后的 `outside(x)`？

打开 `callee/baseline/`。`inputs.txt` 每行是条件、整数和槽初值。`actual.txt` 对应行是状态、槽终值和后续所有事件。在该目录执行 `./call < inputs.txt` 就能重放。保留正确运行的版本，找到一处真实的未内联调用，确认成功结果和失败都能按你的约定越过这条边界。

### 4C　转换合法性与完整交付

前两步能执行，还需要知道转换漏掉某个操作时会怎样。在你选定的阶段写清[转换目标](https://jnfkdsn.github.io/blog/book/courses/mlir/conversion/target.html)。哪些自定义操作必须消失？函数边界是否还允许携带原类型？

保留一份确实含有待转换操作的模块。停用一条必需的规则，确认转换在约定的阶段拒绝它，记录第一处失败。若仍能通过，检查是否有别的规则完成了工作，或目标允许它残留。直到翻译 LLVM IR 时才报错，无法证明前面的合法性检查起了作用。

恢复规则，保留从中间文件继续编译的命令。在实验工程目录去掉 `--case` 和 `--at`，用同一套编译器接收全部基线程序，包括以前的 `shadow` 和 `update`。

```sh
python3 scalar.py --stage baseline --opt "$opt" -- python3 "$project/main.py"
```

旧的 `check.py` 仍能单独复查早期接口。下一项会从这次保存的中间模块所在的位置观察优化。

请交付能重复生成目标的命令、一次真实的函数间失败、一次转换拒绝和你在实验 3 留下的新程序。保留这条未优化的路径。到了[实验 5](./05-analysis.md)，它和新版本都要逐次接受相同的调用。
