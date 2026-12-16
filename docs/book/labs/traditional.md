---
description: 沿一台教学编译器走完第 1–23 章。用独立前端、三次阶段实践和一组寄存器分配实验检验自己的实现。
outline: [2, 3]
---
<script setup>
import LabEntry from '../../.vitepress/theme/LabEntry.vue'
</script>

# 教学编译器项目

[传统编译原理](../courses/traditional-compiler/index.md)从一次真实的 C 函数调用开始。到第 23 章，调用方仍然可以用 C 写，交给它的目标文件已由你自己的编译器生成。中间每次换表示，都可以带上同一份源程序，检查外部看见的行为。

想从头做，先拿下面的独立包。想先看一台编译器怎样工作，直接跳到[参考工程](#reference)。有自己的前端以后，也可以只读后面的实验来设计测试。

## 独立工程从哪里起步 {#workshop}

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

<LabEntry name="workshop" />

独立包只含[接口约定](../../../examples/traditional/workshop/README.md)、[公开用例](../../../examples/traditional/workshop/cases.py)、[检查器](../../../examples/traditional/workshop/check.py)和[空入口](../../../examples/traditional/workshop/main.py)。检查器每次把一个 JSON 请求交给你的程序。写好记号扫描后，在 `examples/traditional/workshop` 运行

```sh
python3 check.py --stage scan -- python3 main.py
```

把 `scan` 换成 `parse`、`bind`、`run` 即可分组检查。使用 C++ 等语言时，替换 `--` 后的命令即可。独立包覆盖前端的一个小子集。后面三项实践各有独立任务，需要保留实现、自己设计的输入和运行记录。

## 从源文件到图　构造前端

**1　记号，第 2 章。** 向[扫描器](../courses/traditional-compiler/frontend/scanner.md)交一份跨行的函数头。让它同时认出 `->` 与减号，给每个记号留下原文位置。试试 `returning`，再给一个非法字符。后面的诊断要能指回这里。

**2　语法树，第 3–4 章。** 把记号流交给自己的分析器。先用 `x - 3 - 2` 和 `x - (3 - 2)` 验证[结合方向](../courses/traditional-compiler/frontend/binding-power.md)，再把树扩展到块和调用。输入末尾多一个数字时，检查分析器有没有悄悄停在一个合法前缀。

**3　绑定和类型，第 5 章。** 在树上记录每次读写对应的声明。回看开头那份程序，尤其注意新声明的初始化式。给一个条件类型错误的程序，确认它在运行前就被拒绝。[声明查找](../courses/traditional-compiler/frontend/names-and-types.md)会决定后面到底有几个变量。

**4　普通控制流图，第 6–8 章。** 让一份绑定树能直接执行，也能[翻译成基本块](../courses/traditional-compiler/control-flow/from-tree.md)。用 `run` 分别核对返回值或错误，以及错误前已经发生的调用。另存实际的图，逐边说明一次执行走过哪里。检查器看不到内部结构。

从这里开始，给自己的语言补上循环、数组视图和带副作用的调用，保留原来的回归用例。也可以在参考工程的独立副本里练习扩展。[实践一](../courses/traditional-compiler/project/first-compiler.md)要给数组元素增加复合赋值，能否只求一次地址是这次验收的关键。

## 从图到优化　保存程序行为

**5　数据流和支配，第 9–10 章。** 给普通图写一个可复用的[工作队列求解器](../courses/traditional-compiler/construction/fixed-point.md)，保存循环回边第二次送来的事实。分别检查到达定义和活跃性需要向哪个方向传播，再为可达块求支配树与支配边界。

**6　SSA，第 11–13 章。** 让每次使用找到唯一的定义。先走通一种构造算法，再用带回边的图检验定义和[沿边使用](../courses/traditional-compiler/construction/edge-live.md)。拿下面两份程序做比较。若一个合流处只剩一个可能的值，你的实现如何表示它？

**7　标量优化，第 14 章。** 让已知分支排除一条边，修正合流处的输入，再尝试[删除无用计算](../courses/traditional-compiler/optimization/dead.md)。把一个没人读取结果的表达式换成可能溢出的运算，检查自己保留了哪些行为。

**8　内存或循环优化，第 15–17 章。** 选一条变换规则，列出依赖的事实、改写会使哪些事实失效。用[可能重叠的地址](#alias)或一次也不进入的循环试着推翻这条规则。保存能触发变化的输入，也保存必须拒绝变换的输入。

[实践二](../courses/traditional-compiler/project/optimizer.md)把自己的优化接进编译器。用参考工程时，`python3 try_pass.py` 的空实现会打印两个 `False`。这只说明两份 SSA 都没发生变化。只有改写确实命中，再检查行为，才检验到了新规则。

## 从优化到交付　把函数交给别人

**9　指令选择和退出 SSA，第 18–20 章。** 把 SSA 值映射到机器操作，再把 φ 拆成各条入边上的复制。用一个交换环检验[并行复制](../courses/traditional-compiler/backend/parallel.md)，确认第一个写入不会破坏第二个读取。

**10　分配位置，第 21 章。** 输出每个活跃值的位置和溢出决定。选一个调用后仍需使用的值，再选一个跨回边的值，沿两条路径检查它们。下面的[分配实验](#swap)演示怎样把寄存器预算和算法的影响分开。

**11　机器代码和接口，第 22–23 章。** 生成可汇编的函数，检查栈帧、符号、重定位和外部调用。把目标文件交给一份独立编译的宿主，分别走完正常返回和错误返回。宿主能否只凭你的接口说明正确调用它？

[实践三](../courses/traditional-compiler/project/delivery.md)要求自己接替一个后端步骤。留下一份最小源程序、生成的目标文件、宿主输入和检查记录。换一台机器复验时，先核对目标平台和调用约定。

## 参考工程　从两个 x 追到一个 φ {#reference}

<LabEntry name="traditional" />

以下实验均在 `examples/traditional/first` 运行。[工程手册](../../../examples/traditional/first/README.md)按章给出更多输入与工具版本。把[局部声明](../../../examples/traditional/first/shadow.toy)换成[对形参赋值](../../../examples/traditional/first/update.toy)，第一处可见差异出现在返回值。

```sh
python3 frontend.py update.toy --run true 10
python3 ssa_cli.py shadow.toy --method idf
python3 ssa_cli.py update.toy --method idf
```

在 `shadow` 里，写进去的是内层变量，出口直接返回形参 `v1`。在 `update` 里，经过真分支才会改写形参，出口处的 `phi [v1.2, B1] [v1, B2]` 要根据来路取值。同一行 `return x`，先要靠绑定决定读的是谁，再由控制流决定读到哪一次写入。

### 内存读取消除的反例 {#alias}

[mark.toy](../../../examples/traditional/first/mark.toy) 在入口读一次 `a[0]`，在出口又读一次。中间只写过 b。先看下面两次调用里，哪一次能用原值替换第二次读取。

```sh
python3 ssa_cli.py mark.toy --opt --memory 0,99 --run 0:1 1:1 1
python3 ssa_cli.py mark.toy --opt --memory 0,99 --run 0:1 0:1 1
```

`0:1` 表示从第 0 格起借用一格。a 固定从第 0 格开始，b 的起点是唯一改动。

| b 的起点 | 返回值 | 调用记录 | 最终内存 |
|---|---:|---|---|
| 1 | 1 | `[1]` | `[0, 1]` |
| 0 | 0 | `[1]` | `[1, 99]` |

两次写入的都是 1。第一次没有碰到 a，最后算的是 `1 - 0`。第二次写入的正是 a 的第一格，最后算的是 `1 - 1`。第二次调用给出一个反例，足以否决“只要变量名不同就能复用”的规则。第一次调用只说明这一个输入恰好可行。每次运行内部，树、普通图、两份 SSA 和各自的优化结果都应该一致。

### 交换循环的寄存器分配 {#swap}

[backend.toy](../../../examples/traditional/first/backend.toy) 里的 `swap` 每轮交换 x 和 y。只用 Python 就能生成三份报告和汇编。以下命令会写入 `runs` 下指定的文件。

```sh
mkdir -p runs
python3 x86.py backend.toy --alloc scan --regs 2 --report runs/scan2.txt -o runs/scan2.s
python3 x86.py backend.toy --alloc scan --regs 3 --report runs/scan3.txt -o runs/scan3.s
python3 x86.py backend.toy --alloc color --regs 3 --report runs/color3.txt -o runs/color3.s
```

在每份报告里找到 `swap params` 后的 `save` 行，读出 `slots`。再看汇编的 `.L.swap.B2`。减法后第一条 `movq` 把结果从 `%rax` 写回分配位置。只数它之后到 `jmp .L.swap.B1` 之前的移动，才得到回边复制的代价。

| 分配方式 | 寄存器预算 | 溢出槽 | 回边上的移动 |
|---|---:|---:|---:|
| 线性扫描 | 2 | 3 | 5 |
| 线性扫描 | 3 | 1 | 4 |
| 图着色 | 3 | 0 | 3 |

前两行只改变预算，后两行只改变算法。即使没有溢出槽，第三行仍要用临时位置完成交换。若只数槽，很容易漏掉这笔代价。

在 Linux x86-64 上装好 GCC，可用 `python3 check_swap.py` 检查这三份汇编。它先用相同参数重新生成文本，确认相符后才编译并加载原文件。只在可信副本中运行。输入 31 和 12，循环 0、1、2 次的结果依次应为 19、−19、19。

要判断哪种策略更快，还需要更多程序。先补上预算为 2 的图着色结果，再选一份有跨调用活跃值的函数。记录实际走过的路径，分别核对行为与计时。如果排序改变，回到分配报告里，看哪一段值的寿命改变了结论。

[回到课程目录](../courses/traditional-compiler/index.md) · [对读真实编译产物](./artifacts.md)
