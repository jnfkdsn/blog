---
description: 沿一次循环的回边走过优化、指令选择、寄存器分配和独立链接。从现成的 SSA、虚拟机器指令或自己的编译器开始。
outline: [2, 3]
---
<script setup>
import LabEntry from '../../.vitepress/theme/LabEntry.vue'
</script>

# 从 SSA 到可以调用的目标文件

把整数 3 传给下面的循环，把上限设为 4。它会调用一次 `outside(3)`，随后返回 3。

```text
v = x
每轮：
    outside(v)
    next = v + 1
    若 next < limit，以 next 作为 v 继续
    否则返回 v
```

在数学草稿里，把 v 更新成 next，等退出时再减一，似乎也不麻烦。在编译器里，这会引出一串具体的决定。旧值要活过调用吗？它和新值能用同一个寄存器吗？退出时，宿主凭什么相信编译器还给它的是正确的整数？

<LabEntry name="workshop" />

解压后进入 `examples/traditional/workshop`，可以从任何一行开始。下面的命令只读输入，不运行读者代码。

| 想接手的工作 | 先观察 |
|---|---|
| 改边与删除无用计算 | `python3 finish.py --case prune --trace` |
| 一维数组、别名与检查次序 | `python3 finish.py --case alias --trace` |
| 退出 SSA | `python3 finish.py --case critical --trace` |
| 分配或发射 | `python3 finish.py --case pressure` |

实现与检查器仍按[前段工程](./graph.md)的方式通信。接入自己的入口后，每一步都能保存为下一步的输入。前半程只需 Python 标准库。真正执行生成的汇编需要 Linux x86-64、GCC 与 binutils。

## 第 7 项　改图以后，重新检查什么 {#opt}

第 6 项里，每条使用必须读到原图相应的那次赋值。现在你可能要把那次赋值整个删掉。在 [prune](../../../examples/traditional/workshop/units/prune.json) 中，入口按 `0 < 1` 决定前往 take 还是直接去 join。

| 时刻 | join 的前驱 | 从入口走到 join 必经的块，除去自己 |
|---|---|---|
| 按原图计算 | start、take | start |
| 删掉假边后 | take | start、take |

在第一次分析时，支配关系按图上的路径计算。你知道常量比较为真，支配算法仍会看到那条捷径。等到真的删了边，新的 φ 输入和新的直接支配者才一起改变。

```sh
python3 finish.py --stage opt --case prune --save runs/p1 -- python3 starter/main.py
```

把最后的命令换成自己的程序。第一次先交一张整理过的图，故意沿用旧支配表。第二次重算，再试着删掉结果无人读取的 `add`。给 x 传入最大的 i32，两次失败分别发生在哪里？前者甚至不用运行程序就能查出来。后者得知道语言对溢出的约定。

[第 7–8 项手册](../../../examples/traditional/workshop/REWRITE.md)给出回复格式。若已有 `bridge.py` 导出的结果，把 `--case prune` 换为 `--input runs/second/nested.ssa.json`，保留旁边同名的普通图。你的名字和图会直接进入下一项。

## 第 8 项　把一个允许的变化和一个反例放在一起 {#memory}

[alias](../../../examples/traditional/workshop/units/alias.json) 先读两次 a 的第一个元素，把其中一次读到的数交给外部，再加一写入 b，最后读 a。返回最后一次与第二次读取之差。下面两次运行都从 `[3,9]` 开始。

| b 借哪一格 | 三次从 a 读到 | 调用记录 | 结果和存储 |
|---|---|---|---|
| 第 1 格 | 3，3，3 | `[3]` | 0，`[3,4]` |
| 第 0 格，与 a 重合 | 3，3，4 | `[3]` | 1，`[4,9]` |

消掉前两次读取中的一次，再尝试复用到最后。第二行足以否决多做的那一步。记下在程序中确实能证明的事实。编译时没有这张表里 b 的起点。

换到 [ordered](../../../examples/traditional/workshop/units/ordered.json)，第二个视图长度可以为零。第一次写入 9 后，先检查新位置才会调用外部函数。交换检查和调用，即使错误和最终数组都对，外部也会多看到一个 7。检查器为什么保留整列调用记录，到这里就能看出来。

可以从 `--stage storage` 导出自己的位置操作。也可以先做[循环外提](../../../examples/traditional/workshop/units/loop.json)，试一次循环体根本不执行的输入。保存一次真正发生的变换和一个必须拒绝的近例，再回到[优化器实践](../courses/traditional-compiler/project/optimizer.md)检查变换次序。

## 第 9 项　只有回边才更新 v {#select}

打开[开头那个循环的 SSA](../../../examples/traditional/workshop/units/critical.json)。第一次进入 head，φ 取形参 x。以后从 head 回到 head，φ 取 next。退出时沿另一条边把本轮的 v 交给返回指令。

| 跳转时刻 | v | next | 要执行的动作 |
|---|---:|---:|---|
| x=1，第一轮 | 1 | 2 | 回到 head，传入 2 |
| 第二轮 | 2 | 3 | 回到 head，传入 3 |
| 第三轮 | 3 | 4 | 去 exit，返回 3 |

如果把 `v ← next` 放在 head 最后一次比较之前，前两轮可能完全看不出问题。第三轮一旦走向出口，返回的却是 4。把复制放在 head 最前面也有疑点，第一次到这里根本没有 next。这条边的两端都有别的去路或来路。画出一个只在走回边时才执行复制的块，再决定分支的两个目标。

```sh
python3 finish.py --stage select --case critical --save runs/v9 -- python3 starter/main.py
python3 finish.py --input runs/v9/critical.machine.json --trace
```

再把两项更新放在同一条边上。[swap](../../../examples/traditional/workshop/units/swap.json) 会让两个旧值互换去向。用一轮和两轮检验并行读取。接下来即使把正确的虚拟复制落成顺序的机器指令，也需要再检查一次。

## 第 10 项　两种冲突 {#alloc}

[pressure](../../../examples/traditional/workshop/machines/pressure.json) 中，先算 `a=x+1` 和 `b=x-1`，再调用 `outside(x)`，最后返回 `a+b`。池中只有 `%r10` 与 `%rbx` 时，明明两个整数就能装满两个位置，为什么仍可能需要栈槽？

把时间停在回调内部。a 和 b 都还得回来，外部却有权把 `%r10` 改掉。即使回调返回值不再被使用，把原来的 a 放在那里也不安全。再回到调用前，检查 x 最后一次使用与 a、b 的关系。沿[位置手册](../../../examples/traditional/workshop/MACHINE.md)交出自己的分配。

[holes](../../../examples/traditional/workshop/machines/holes.json) 里会碰到另一种冲突。按文件顺序把所有块排成一列，x 在最前面进入、最后才用，中间还排着另外一条分支。沿着那条路走下去，根本不会再读 x。保持块顺序、寄存器预算和选人顺序不动，只改变如何表示活跃范围。把多出来的冲突、实际槽位和执行到的槽访问分别记下来。

## 第 11 项　用另一个程序检查生成的代码 {#emit}

先用所有值都住栈槽的版本排除分配因素。只在可信代码上执行下面的命令。

```sh
python3 finish.py --stage emit --case rotation --registers 0 --save runs/stack -- python3 starter/main.py
```

在 `runs/stack/rotation.native` 中找到汇编、目标文件和独立编译的宿主。用 `readelf -Wsr f.o` 查导出的符号。再选含有调用的 pressure，对照 `outside` 的重定位、回调参数和返回后的寄存器。故意少恢复一个用过的保存寄存器，哪怕结果仍对，[调用者](../../../examples/traditional/workshop/host/caller.s)也能指出接口已经被破坏。

准备好全程编译时，按[机器端手册](../../../examples/traditional/workshop/MACHINE.md)用 `--stage chain` 串起来。最后把同一份目标文件交给[另一个 C 调用者](../courses/traditional-compiler/project/delivery.md)，换一组编译时看不到的输入。能用接口说明重建这次调用，才算把函数交付出去。
