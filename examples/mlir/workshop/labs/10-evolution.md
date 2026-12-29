---
title: 实验 10　语言扩展与编译器回归
description: 维护已交付的编译器。从短路条件、逐点函数组合或自选需求中选一项，找出旧假设失效的位置，交付新程序和能独立重放的回归。
outline: [2, 3]
---

# 实验 10　语言扩展与编译器回归

假设今天把你的编译器交给同事。他写了一段程序，语法正确，解释器也能运行，编译器却拒绝了。你决定支持这种写法。很快，第一份程序能跑了，过去用于删除一次溢出检查的证明却开始让你不放心。

这次交付要同时回答两个问题。**新程序的含义怎样传到机器代码？旧优化在哪些程序上依然成立？**

从[实验 5](./05-analysis.md)交付的标量编译器出发，可以选短路条件。从[实验 8](./08-dispatch.md)或[实验 9](./09-schedule.md)的数组版本出发，可以选两个逐点函数的组合。也可以接一项同伴提出的新需求。选一条路线完成即可。

[下载编译器构造与演进实验包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

## 在动手之前留下旧版本

保留一份可以重新构建的旧工程、一条曾经通过的命令和当时的编译产物。挑一项过去确实生效的优化，用一句话写下它成立的前提。然后找出第一份无法处理的新程序，试着用旧工具编译它。

以下命令都从 `examples/mlir/workshop` 运行。两条分别对应两条路线，预期都会报告 `[unsupported]`。

```sh
python3 scalar.py --tree --input changes/gate.toy
python3 arrays.py --tree --input changes/pair.toy
```

这只能说明过去交给编译器的绑定树有一条界限。比如，标量入口不导出 `&&`，数组入口只允许一个用户辅助函数。此时个人编译器还没有收到请求。新入口 [evolve.py](../evolve.py) 放宽了这些限制，仍使用同一门 `.toy` 语言的解析、绑定和源解释。

如果自己的驱动只报告“不认识第 4 版协议”，先接好新请求，再观察旧组件能走到哪里。原来是否认为所有表达式的子节点都要求值？是否把唯一的辅助函数当成了调用的目标？沿实际程序找到这样的决定。它可能写在生成器里，也可能藏在一张从未需要区分函数的分析表中。

## 标量路线　带效果的短路条件

调用者希望用一个开关决定是否尝试一次可能失败的计算。以下是 [gate.toy](../changes/gate.toy)。

```text
fn bump(v: i32) -> i32 {
    return outside(v) + 1
}

fn choose(c: bool, x: i32) -> i32 {
    var y: i32 = 7
    if c && bump(x) > 0 { y = 31 }
    return outside(y)
}
```

`p && q` 先求 `p`。若它为假，整个条件已经确定，`q` 不执行。`p || q` 在左侧为真时就能确定。若左侧求值本身失败，连这个判断也无法作出。两种运算都要求两个操作数静态上具有布尔类型。

### 短路求值如何改变调用记录

```sh
python3 evolve.py --source --case gate   --at 0 2147483647 --at 1 2147483647
python3 evolve.py --source --case either --at 0 2147483647 --at 1 2147483647
python3 evolve.py --tree --case gate
```

对 `gate.toy` 中的 `choose(false, 2147483647)`，只有最后一次 `outside(7)`。如果先求两个操作数再选布尔值，第一次记录就会变成 2147483647，随后加法溢出。此时再看 `c` 已经来不及了。把最大整数换成 0，误执行的加法能够成功，错误仍会表现在事件里。

[either](../changes/either.toy) 只把 `&&` 换成了 `||`。请对照两次调用，画出同一个整数在哪些执行中能到达 `bump`。再选一组没有溢出、仅靠事件就能分辨错译的输入，加入自己的测试。

### 哪些事实能跟着边进入右侧

第三份程序 [guard](../changes/guard.toy) 用了一个看起来更有帮助的条件。

```text
if (outside(x) < 2147483647 || c) && bump(x) > 0 { y = 31 }
```

在实际会执行 `bump(x)` 的位置，能否使用 `x < 2147483647` 作为消除溢出检查的依据？请在自己的表示里列出进入该位置的执行。对照[可执行边与块参数](https://jnfkdsn.github.io/blog/book/courses/mlir/analysis/edges.html)，说明条件的真值、参数的范围和调用已经产生的效果各自从哪里来。改变一个逻辑连接词或一个条件，构造一份能改变优化决定的程序。

交付对这一类表达式的支持，包括你的输入里没出现过的名字、常量和嵌套组合。先运行无优化版本，再打开实验 5 的优化。指出一处确实可以利用的新事实，或说明原分析为什么拿不到它，并用反例说明哪个更强的结论不能直接使用。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 evolve.py --stage compare --case gate   --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --stage compare --case either --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --stage compare --case guard  --opt "$opt" -- python3 "$project/main.py"
```

## 数组路线　把一个函数的结果传给下一个

调用者希望保留两个可以分别修改的变换，在一次循环中完成它们。原来的循环体只有一处变化。

```text
b[i] = second(first(a[i]))
```

[pair](../changes/pair.toy) 中，`first` 把过大的输入限制在 2147483645，再加 1。`second` 给收到的值再加 1。单独看 `second` 的签名，允许传入所有 `i32`。只看它的函数体，最大整数显然不能安全地再加 1。可是这一次的实参一定来自 `first`。

### 事实在两个函数之间怎样交接

把 `first` 的上界提高 1，就得到 [edgepair](../changes/edgepair.toy)。函数名、类型、循环与第二个函数的定义完全相同。用下面的命令观察这一次修改。

```sh
python3 evolve.py --source --case pair     --trial full
python3 evolve.py --source --case edgepair --trial full
python3 evolve.py --source --case marked   --trial full --trial short-b
python3 evolve.py --tree --case pair
```

`full` 使用同一块存储 `[2, 2147483647, 7, 0]`，前两格供读取，后两格供写入。两份程序都先把第三格改为 4。到了第二轮，`pair` 写入最大整数，`edgepair` 却在 `second` 中溢出。第一轮已经完成的写入依然有效。

[marked](../changes/marked.toy) 让 `second` 在加法前记录实参。`short-b` 把目的视图缩短一格。请判断这会使哪次函数调用消失。若改成先完整执行所有 `first`，再完整执行所有 `second`，在哪些条件下还会有同样的可见行为？再给 `first` 加一处调用，试着让两个次序在没有失败时也能被区分。

### 把组合接回真实的数组入口

让编译器按实际被调函数建立联系。交出一个能发生组合的结构化版本，以及一份不能照用相同证明的程序。至少让 `pair` 在足够长且独立的视图上实际进入张量实现，再用右移一格的重叠输入检验回退。对可能失败或有事件的调用，必须保留发生过的写入与调用顺序。允许先使用顺序实现。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 evolve.py --stage compare --case pair     --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --stage compare --case edgepair --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --stage compare --case marked   --opt "$opt" -- python3 "$project/main.py"
```

回看 `pair` 的 `changed` 调用。它必须走张量路径，输入前两项分别是最大整数和比它小 1 的整数。两项都应该得到最大整数。短例中的 `full` 也含极值，可它的两个视图共享一块存储，编译器有可能一直交给顺序路径。若只在这里检查极值，就可能漏掉张量版本中丢失的限幅。

再自选一对函数，交换定义顺序，改变其中一份定义，仍用同一个命令从头编译。对照两次识别时究竟读了哪一份函数的事实。若分析会在一次编译中保留，另行检查修改函数体后哪些结果应当失效。分次启动驱动只能检验重新编译。

## 开放路线　由使用者提出一项变化

也可以先把编译器交给一位同伴，让他写出第一份不被接受的程序。独自学习时，可以从一个现有调用约定入手。例如，旧版允许调用者在失败后看到已经完成的写入，新的调用者却要求失败后整块输出保持原样。哪些旧的执行方式还有依据？新约定在哪里声明，旧程序怎样继续获得原来的行为？

双方先约定输入、可见结果、错误和仍须兼容的程序。由你设计新增观察，必要时在个人副本里扩展前端或宿主。至少让一个原先无法处理的程序从真实入口编译、链接并执行。只为这个输入另写一个函数，无法说明原编译器已经具备这项能力。

## 把新版交给下一位使用者

用[交付手册](../DELIVERY.md)核对新入口和旧接口。按自己的路线选下列一条命令。数组路线同时检查旧标量程序。

```sh
python3 evolve.py --regress scalar --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --regress arrays --opt "$opt" -- python3 "$project/main.py"
```

公共回归只抽查过去的几个程序。再把自己最早的生成器、单独运行的 Pass、实验 5 的检查消除和做过的调度分别重放一次。旧版若曾经正确删掉一项检查，新版把所有优化都关掉，数值仍然可能全部通过。请把那一项检查如何去留也变成可复核的证据。

可以先对照[工程评审示范](../REVIEW.md#own)，挑出一条在旧版和新版上都该成立的结论，试着推翻它。交付时，让另一位读者只拿到你的工程和说明。看他能否完成三件事。

1. 在同一个新输入上重现旧版的限制、看见新版实际交付的结果，并区分前端拒绝、转换失败和程序运行时失败。
2. 从一项可观察差异找到最早改变判断的 IR 或分析事实。若第一版设计已经能正确扩展，就改掉一条前提，看原判断从哪里开始失效。
3. 自己换一份合法输入，再用旧命令确认原有程序与优化没有悄悄退化。

如果想把结课项目继续做成研究，可以选一个更窄的问题。比如，改变受检加法的展开时机，其余配置保持不变。先留出一组未用于设计规则的程序，逐处记录哪些加法按源语义确实安全、分析实际证明了哪些、改写利用了哪些，最后才看有多少循环进入结构化路径。对没有独立证明的情形保留“未知”。[分析与改写各自错过了什么](https://jnfkdsn.github.io/blog/book/courses/mlir/research/misses.html)提供了区分这些原因的方法。

回看第一项实验，调用者只能给出一个布尔值和一个整数。现在他能换程序、换调用条件，还能要求你修改语言。十项实验最终留下的是一份仍能回答这些请求的编译器，以及一组能告诉维护者何时不该相信旧结论的程序。
