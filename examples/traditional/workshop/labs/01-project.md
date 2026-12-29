---
description: 沿一台教学编译器走完第 1–23 章。从自己的前端走到 SSA，也能单独实现分析、优化或后端，在三次阶段实践中保留可复查的证据。
outline: [2, 3]
---

# 教学编译器项目

[传统编译原理](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/)从一次真实的 C 函数调用开始。到第 23 章，调用方仍然可以用 C 写，交给它的目标文件已由你自己的编译器生成。中间每次换表示，都可以带上同一份源程序，检查外部看见的行为。

**从头写一遍**，先下载下面的独立包。前六项交出一份能重放的 SSA。接着完成[第 7–11 项的优化、选指、分配与宿主交付](./03-delivery.md)。每走完一段，保留让下一个阶段能直接使用的文件。

**只做一项**，可以从[一张图](./02-graph.md)、[一条待实现的优化](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/optimizer.html)或[一次位置分配](#swap)开始。想先运行现成编译器，直接跳到[参考工程](#reference)。

<a id="workshop"></a>

## 独立工程从哪里起步

给你一段程序。编译器读到新声明时，手里已经有一个同名的参数 x。

```text
fn f(c: bool, x: i32) -> i32 {
    if c {
        var x: i32 = x + 1
        outside(x)
    }
    return x
}
```

把 `true, 10` 和 `false, 10` 分别代进去。标出三个读取位置各自对应的声明。再令 x 一开始就等于 2147483647。如果加法溢出，执行到哪里就该停下？这几行程序能一直用到分支优化和后端的错误处理。

[下载独立工程 · 从源码到目标文件实验包](https://jnfkdsn.github.io/blog/examples/labs/workshop.zip)

包中的[前端手册](../README.md)列出各步文法和输出。把空入口复制到自己的项目里，可以保留独立的修改历史。下方命令按直接使用解压副本演示。打开[公开用例](../fixtures/cases.py)，在[空入口](../starter/main.py)接入自己的实现。[检查器](../check.py)每次把一个 JSON 请求交给你的程序。写好记号扫描后，在 `examples/traditional/workshop` 运行

```sh
python3 check.py --stage scan -- python3 starter/main.py
```

把 `scan` 换成 `parse`、`bind`、`run` 即可分组检查。使用 C++ 等语言时，替换 `--` 后的命令即可。包里的另一份[图与 SSA 手册](../BRIDGE.md)从循环开始。尚未写前端，也可以用 `python3 bridge.py --case count --trace` 观察一张图怎样接收四组输入。

## 从源文件到图　构造前端

**1　记号，第 2 章。** 向[扫描器](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/frontend/scanner.html)交一份跨行的函数头。让它同时认出 `->` 与减号，给每个记号留下原文位置。试试 `returning`，再给一个非法字符。后面的诊断要能指回这里。

**2　语法树，第 3–4 章。** 把记号流交给自己的分析器。先用 `x - 3 - 2` 和 `x - (3 - 2)` 验证[结合方向](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/frontend/binding-power.html)，再把树扩展到块和调用。输入末尾多一个数字时，检查分析器有没有悄悄停在一个合法前缀。

**3　绑定和类型，第 5 章。** 在树上记录每次读写对应的声明。回看开头那份程序，尤其注意新声明的初始化式。给一个条件类型错误的程序，确认它在运行前就被拒绝。[声明查找](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/frontend/names-and-types.html)会决定后面到底有几个变量。

**4　从语法树生成可执行的控制流图，第 6–8 章。** 让一份绑定树能直接执行，也能[翻译成基本块](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/control-flow/from-tree.html)。用 `run` 核对两次执行的返回值或错误，以及错误前已经发生的调用。接下来分别处理循环与存储。

- **循环。** 给自己的前端加上比较、循环和回边。让 [`cfg` 交出实际的图](./02-graph.md#cfg)，用不同实参反复执行。把保存的图交给第 5 项。
- **存储。** 加入一维数组视图、重叠参数与越界检查。用调用顺序和最终内存检查求值顺序。[实践一](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/first-compiler.html)要给数组元素增加复合赋值，能否只求一次地址是这次验收的关键。单学标量 SSA 时可以稍后再做，全程实现要在内存优化之前接回这部分。

## 从图到 SSA　追踪每一次写入

**5　数据流分析与支配关系，第 9–10 章。** 给普通图写一个可复用的[工作队列求解器](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/fixed-point.html)，保存循环回边第二次送来的事实。分别检查到达定义和活跃性需要向哪个方向传播，再为可达块求支配树与支配边界。[用七张图或自己的图逐项核对](./02-graph.md#flow)。

**6　SSA 构造与沿边取值，第 11–13 章。** 让每次使用找到唯一的定义。先走通一种构造算法，再用带回边的图检验定义和[沿边使用](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/construction/edge-live.html)。把[自己的 SSA 和普通图一起核对](./02-graph.md#ssa)。保留一处只改出口读取的对照，解释合流处哪些 φ 必须保留，哪些可以省掉。

<a id="scalar"></a>

## 改写与验证　保存程序行为

**7　标量优化与支配关系重算，第 14 章。** 从第 6 项留下的 SSA，或用 [scalar.toy](https://jnfkdsn.github.io/blog/examples/traditional/programs/scalar.toy) 生成的图开始。先让已知分支排除一条边，修正合流处的输入，再尝试[删除无用计算](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/optimization/dead.html)。把一个没人读取结果的表达式换成可能溢出的运算，检查自己保留了哪些行为。每改一次图就保存一份执行结果，定位第一次分歧。[第 7 项检查器](./03-delivery.md#opt)允许删指令或改边，重查支配关系和行为。

**8　内存优化与循环外提的合法性，第 15–17 章。** 选一条变换规则，列出依赖的事实、改写会使哪些事实失效。拿[三份存储输入和一个循环](./03-delivery.md#memory)，用[可能重叠的地址](#alias)或一次也不进入的循环试着推翻这条规则。保存能触发变化的输入，也保存必须拒绝变换的输入。

[实践二](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/optimizer.html)把自己的优化接进编译器。用参考工程时，`python3 -m experiments.optimization.try_pass` 的空实现会打印两个 `False`。这只说明两份 SSA 都没发生变化。只有改写确实命中，再检查行为，才检验到了新规则。

<a id="从优化到交付-把函数交给别人"></a>

## 从指令选择到独立链接

**9　指令选择与退出 SSA，第 18–20 章。** 先比较[只被分支使用一次和再次被使用的布尔值](./03-delivery.md#select)，选择比较与跳转指令。再沿[临界边](./03-delivery.md#edge-copy)为 φ 安排复制。用一个交换环检验[并行复制](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/backend/parallel.html)，确认第一个写入不会破坏第二个读取。留下虚拟位置的读写和调用限制。可以先把所有值放在栈上，走通一次第 11 项，给寄存器分配留一份对照。

**10　寄存器分配中的压力、跨调用存活与活跃空洞，第 21 章。** 拿自己的机器块、[独立包的四份机器输入](./03-delivery.md#alloc)或[参考工程的指令选择结果](https://jnfkdsn.github.io/blog/examples/traditional/toycc/backend/x86/machine.py)，输出每个活跃值的位置和溢出决定。先固定指令，只增加可用寄存器。再固定分配，把一次复制换成外部调用。最后看活跃空洞会不会让互斥分支上的值发生冲突。下面的[分配实验](#swap)演示怎样把寄存器预算和算法的影响分开。

**11　x86-64 代码生成、链接与调用约定验证，第 22–23 章。** 生成可汇编的函数，检查栈帧、符号、重定位和外部调用。把目标文件交给[一份独立编译的宿主](./03-delivery.md#emit)，分别走完正常返回和错误返回。宿主能否只凭你的接口说明正确调用它？

[实践三](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/delivery.html)要求自己接替一个后端步骤。留下一份最小源程序、生成的目标文件、宿主输入和检查记录。换一台机器复验时，先核对目标平台和调用约定。

<a id="reference"></a>

## 参考工程　从两个 x 追到一个 φ

[下载传统编译原理实验包](https://jnfkdsn.github.io/blog/examples/labs/traditional.zip)

以下实验均在 `examples/traditional` 运行。[源码路线](https://jnfkdsn.github.io/blog/examples/traditional/README.md.txt)从命令行走到各个模块，[复现手册](https://jnfkdsn.github.io/blog/examples/traditional/GUIDE.md.txt)按章列出输入和工具版本。

从 [driver.py](https://jnfkdsn.github.io/blog/examples/traditional/toycc/driver.py) 看编译器，`read_module` 交出绑定树与普通图，`build_ssa` 接受普通图，`assembly` 把一组函数编成汇编。要单独观察一个停点，在 `python3 -m toycc programs/update.toy` 后加 `--emit ast`、`--emit cfg`、`--emit ssa` 或 `--emit asm`。

把[局部声明](https://jnfkdsn.github.io/blog/examples/traditional/programs/shadow.toy)换成[对形参赋值](https://jnfkdsn.github.io/blog/examples/traditional/programs/update.toy)，第一处可见差异出现在返回值。

```sh
python3 -m toycc programs/update.toy --run true 10
python3 -m toycc --emit ssa programs/shadow.toy --method idf
python3 -m toycc --emit ssa programs/update.toy --method idf
```

在 `shadow` 里，写进去的是内层变量，出口直接返回形参 `v1`。在 `update` 里，经过真分支才会改写形参，出口处的 `phi [v1.2, B1] [v1, B2]` 要根据来路取值。同一行 `return x`，先要靠绑定决定读的是谁，再由控制流决定读到哪一次写入。

<a id="alias"></a>

### 内存读取消除的反例

[mark.toy](https://jnfkdsn.github.io/blog/examples/traditional/programs/mark.toy) 在入口读一次 `a[0]`，在出口又读一次。中间只写过 b。先看下面两次调用里，哪一次能用原值替换第二次读取。

```sh
python3 -m toycc --emit ssa programs/mark.toy --opt --memory 0,99 --run 0:1 1:1 1
python3 -m toycc --emit ssa programs/mark.toy --opt --memory 0,99 --run 0:1 0:1 1
```

`0:1` 表示从第 0 格起借用一格。a 固定从第 0 格开始，b 的起点是唯一改动。

| b 的起点 | 返回值 | 调用记录 | 最终内存 |
|---|---:|---|---|
| 1 | 1 | `[1]` | `[0, 1]` |
| 0 | 0 | `[1]` | `[1, 99]` |

两次写入的都是 1。第一次没有碰到 a，最后算的是 `1 - 0`。第二次写入的正是 a 的第一格，最后算的是 `1 - 1`。第二次调用给出一个反例，足以否决“只要变量名不同就能复用”的规则。第一次调用只说明这一个输入恰好可行。每次运行内部，树、普通图、两份 SSA 和各自的优化结果都应该一致。

<a id="swap"></a>

### 交换循环的寄存器分配

[backend.toy](https://jnfkdsn.github.io/blog/examples/traditional/programs/backend.toy) 里的 `swap` 每轮交换 x 和 y。只用 Python 就能生成三份报告和汇编。以下命令会写入 `runs` 下指定的文件。

```sh
mkdir -p runs
python3 -m toycc --emit asm programs/backend.toy --alloc scan --regs 2 --report runs/scan2.txt -o runs/scan2.s
python3 -m toycc --emit asm programs/backend.toy --alloc scan --regs 3 --report runs/scan3.txt -o runs/scan3.s
python3 -m toycc --emit asm programs/backend.toy --alloc color --regs 3 --report runs/color3.txt -o runs/color3.s
```

在每份报告里找到 `swap params` 后的 `save` 行，读出 `slots`。再看汇编的 `.L.swap.B2`。减法后第一条 `movq` 把结果从 `%rax` 写回分配位置。只数它之后到 `jmp .L.swap.B1` 之前的移动，才得到回边复制的代价。

| 分配方式 | 寄存器预算 | 溢出槽 | 回边上的移动 |
|---|---:|---:|---:|
| 线性扫描 | 2 | 3 | 5 |
| 线性扫描 | 3 | 1 | 4 |
| 图着色 | 3 | 0 | 3 |

前两行只改变预算，后两行更换了分配器。即使没有溢出槽，第三行仍要用临时位置完成交换。若只数槽，很容易漏掉这笔代价。[两种实现](https://jnfkdsn.github.io/blog/examples/traditional/toycc/backend/x86/allocate.py)同时改变了活跃范围的表示、处理次序和选择策略。想单独研究活跃区间里的空洞，先固定指令、块序和预算，在同一个分配器中改变怎样处理空洞，再找一份让差异消失的输入。

在 Linux x86-64 上装好 GCC，可用 `python3 -m experiments.backend.check_swap` 检查这三份汇编。它先用相同参数重新生成文本，确认相符后才编译并加载原文件。只在可信副本中运行。输入 31 和 12，循环 0、1、2 次的结果依次应为 19、−19、19。

要判断哪种策略更快，还需要更多程序。先补上预算为 2 的图着色结果，再选一份有跨调用活跃值的函数。记录实际走过的路径，分别核对行为与计时。如果排序改变，回到分配报告里，看哪一段值的寿命改变了结论。

[回到课程目录](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/) · [对读真实编译产物](https://jnfkdsn.github.io/blog/book/labs/artifacts.html)
