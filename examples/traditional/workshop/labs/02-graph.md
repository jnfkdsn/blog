---
title: 从自己的控制流图到 SSA
description: 独立实现第 4–6 项。沿同一个循环对照实际执行、数据流事实与 SSA，在自己的图和七张教学图之间切换。
outline: [2, 3]
---

# 从自己的控制流图到 SSA

写完一个能执行循环的编译器，已经可以告诉别人 `f(false, 3)` 返回 0。接下来要把循环里的每一次赋值都换成新名字。麻烦在于，循环头只有一行比较，它在运行时却会读到好几个不同的值。

```text
fn f(c: bool, x: i32) -> i32 {
    while 0 < x {
        outside(x)
        x = x - 1
    }
    return x
}
```

`outside` 记下实参，然后原样返回。这里的 c 沿用前端练习的函数签名，没有参与计算。将 x 设为 3，先后走到循环头四次。留意第二次和第三次，读到的整数变了，给它赋值的那条指令却没变。

<!-- figure: LoopVisits -->

**传入 3 时，循环头的比较读了四次 x，程序里却只有两处给 x 赋值。** 一处是函数接收参数，另一处是循环体的减法。编译器在调用之前要做出一份安排，既能处理这四次比较，也能处理第一次比较就退出的情形。

## 选择起点

这是[教学编译器项目](./01-project.md)的第 4–6 项。下载同一个独立包即可。第一次只需 Python 3.9 或更新版本，自己的实现可以用其他语言。

[下载独立工程 · 从源码到目标文件实验包](https://jnfkdsn.github.io/blog/examples/labs/workshop.zip)

上面的命令会进入解压后的 `examples/traditional/workshop`，列出前端用例。留在这个目录，再运行

```sh
python3 bridge.py --case count --trace
```

先把输出和上面的四次读取对齐。现在运行的是[包内图](../graphs/count.json)。`starter/main.py` 留给你实现，后面的检查才会启动它。`--` 后面可以替换成自己的可执行程序。接口、完整指令表和最小回复在包内的 [BRIDGE.md](../BRIDGE.md)。

- 从文本写起，先做[记号、语法树和绑定](./01-project.md#workshop)，再接第 4 项。
- 手头已有图，按 `count.json` 的格式另存一份。给自己的图配上手算的预期，从第 5 或第 6 项进入。
- 只想实现一个算法，直接选[数据流和支配](#flow)或 [SSA](#ssa)。这两项都给你完整的普通图。

<a id="cfg"></a>

## 第 4 项　从语法树生成可执行的控制流图

`run` 的输入里有源码和实参，输出是两个执行器看到的结果。`cfg` 的请求里只给源码。交出图以后，检查器才会选取具体的输入。

先接已有的分支，再支持 `while`。先做的 [branch](../graphs/branch.json) 改写形参，[shadow](../graphs/shadow.json) 只改动内层变量。等这两张图的调用和返回都对了，再把循环体末尾接回条件。最后的 [nested](../graphs/nested.json) 在循环体内又分了两条路，让一次溢出有机会发生在第二轮。

```sh
python3 bridge.py --stage cfg --case branch --trace -- python3 starter/main.py
python3 bridge.py --stage cfg --save runs/first -- python3 starter/main.py
python3 bridge.py --input runs/first/count.json --trace
```

第二条命令会保存四份文件。第三条命令现在跑的是**你自己的图**。如果你在循环体末尾多加了一个只负责跳转的块，轨迹里就应该多出它。块名、数量和临时量都不用和教材相同。请在自己的轨迹中找出第一次使用减法结果的那条边。

数组和重叠视图可以另做[阶段实践一](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/first-compiler.html)。这里先把可反复赋值的标量处理好。

<a id="flow"></a>

## 第 5 项　数据流分析与支配关系

如果编译时还不知道 x 的初值，仍然能从循环头的入边和出边推断两类事实。

往回找，哪些写入能够到达这里，中途没有再给同一个位置赋值？往前找，这个位置现在的值，沿哪条路能在下次改写前被读到？前一个问题从定义出发向后继传播，后一个问题从读取出发向前驱传播。分别把[到达定义](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/reaching.html)和[活跃性](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/liveness.html)写进自己的分析器。

```sh
python3 bridge.py --stage flow --case count --part reach -- python3 starter/main.py
python3 bridge.py --stage flow --case self --part live -- python3 starter/main.py
python3 bridge.py --stage flow --case cascade --part dom -- python3 starter/main.py
```

在 [self](../graphs/self.json) 里，`again` 有一条自环，还有一条入边来自永远走不到的 `ghost`。先在纸上删掉从入口到不了的部分，再给工作队列选一个初始顺序。留下最后一次集合发生变化的记录。换个顺序，如果答案变了，先查回边能不能让刚处理过的块重新入队。

还有一个更隐蔽的错误。假设你把 `idle` 放进 `again` 的入口活跃集合。沿自环传播一圈，它又回到原处，方程两边甚至可以相等。可从这里出发，究竟能走到哪一处读取？如果找不到，试着从空集重新求解。这里需要的是有实际使用依据的最小解。

再看 [cascade](../graphs/cascade.json)。从入口去某个块，哪些地方无论如何都得经过？哪一条旁路会结束这种保证？在输出里给出[直接支配者](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/dominators.html)和[支配边界](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/frontier.html)。最后去掉 `--part`，对七张图检查全部事实。

```sh
python3 bridge.py --stage flow -- python3 starter/main.py
python3 bridge.py --stage flow --input runs/first/count.json -- python3 starter/main.py
```

第二条需要先保存自己的图。把它和教材图的报告放在一起。拆块可能改变直接支配者，也会改变定义所在的指令位置。核对的是每张输入图上应该成立的事实。

<a id="ssa"></a>

## 第 6 项　SSA 构造与沿边取值

回到开头的比较。沿入口到达时 x 来自形参，沿回边到达时 x 来自刚执行的减法。可以给循环头接到的值取一个新名字，让 φ 按实际来边决定取哪一个实参。这样，比较只引用这个新名字，编译器也不用猜循环会执行几次。

选择[迭代支配边界与重命名](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/placement.html)或[按需构造](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/sealed.html)中的一种。在自己的程序里完成构造，先别做复制传播。导出时保留原图的指令位置和边。

```sh
python3 bridge.py --stage ssa --case branch --trace -- python3 starter/main.py
python3 bridge.py --stage ssa -- python3 starter/main.py
```

**试一次能骗过执行结果的改动。** 在 `branch` 的真侧，x 被写成 7。如果传入的 x 刚好也是 7，误用旧形参会返回相同的结果。试着在自己的实现副本里制造这个错误，先只留下这组实参，再换成 10。分清哪一次可以从结果发现问题，哪一次必须看值的来源。

一般的 [SSA 验证器](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/verify.html)只拿到了转换后的程序。这里还能看见改名前的图，因而可以沿入边回查最近一次写入。即使旧名字类型正确、定义也支配使用，仍可能接错。反过来，只要来源正确，多留一个合法的 φ 也可以通过。到了第 7 项，删块、改边和替换常量都可能合法，这种按原位置核对的方法就需要换掉。

<a id="两个合流点-一处改动"></a>

### 出口活跃性怎样影响 φ 的放置

拿 `cascade.json` 另存一份，先写下对 x 的预测。然后只把出口的 `return x` 改成 `return 1`，按新语义更新预期，保持调用和其他指令不动。比较两次构造中的候选位置、实际生成和最终保留的 φ。若两份结果一样多，检查构造时有没有使用活跃性，简化又发生在何时。

还有一类候选容易误判。`start` 可以直接走到 `end`，这条路径上有些临时量从未定义。把“有值却没人再读”和“有一条来路根本没有值”分开。遇到后一种情况，先回到普通图找真实的读取，别为了填满一行 φ 随手补一个 0。

<a id="让工程离开教材样例"></a>

## 用自己的控制流图联查分析与 SSA

全程实现完成后，在新目录保留一次完整记录。

```sh
python3 check.py -- python3 starter/main.py
python3 bridge.py --stage chain --save runs/second -- python3 starter/main.py
python3 bridge.py --input runs/second/nested.json --trace
```

`chain` 用同一份源码对照树与图，再把你导出的图交给分析和 SSA。`nested.json` 可以重放，旁边的 `nested.flow.json` 和 `nested.ssa.json` 分别保留分析结果与重命名。每通过一步就写一份文件。若在最后一步失败，用已保存的图单独调试，修复后换一个新目录跑完整条命令。单项实现也可以用 `--save` 保存自己的那一步。

最后换成一段自己的程序，或一张没有见过的图。先写预期，用 `--input` 读入。留下能使一个错误版本失败的最小输入，并指出第一次接错的是哪个值、哪条边。读者交给下一步的成果是一份能继续改、能随时重放的程序。接着回到[第 7 项，标量优化与支配关系重算](./03-delivery.md#opt)。
