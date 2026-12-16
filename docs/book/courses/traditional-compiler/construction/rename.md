---
title: 沿支配树重命名
description: 为每个原变量维护一个定义栈，在支配树上决定当前版本，再沿控制流边补全循环头和分支合流处的 φ。
keywords: SSA 重命名、rename、定义栈、支配树、def-use
updated: 2026-12-16
pageClass: compact-tables
---

<script setup>
import RenameTrace from './RenameTrace.vue'
</script>

# 沿支配树重命名

[上一节](./placement.md)已经确定，`carry` 的 H 和 J 都要给 x 放一条 φ。可以先替这两个结果各取一个新名字，把输入留空。下面就是[构造器](../../../../../examples/traditional/first/construct.py)刚为它们预留的位置。

```text
H   v2.1 = φ [ ?, A ], [ ?, J ]
J   v2.2 = φ [ ?, T ], [ ?, F ]
```

后缀只用于区分静态定义。真正最先执行的初始化语句还没得到名字，稍后会叫 `v2.3`。若把编号最大理解为最近，就连第一次进循环也读不对。

## 把两种边分开用

左边的控制流图决定执行时从哪一侧进入。右边的支配树决定生成代码时，进入某块一定已经有哪些定义可用。记得 H 是循环头，B 测试正负，T 累加，F 不做改动，J 递增下标，X 返回。

```text
控制流的后继           支配树
A → H                  A
H → B, X               └─ H
B → T, F                  ├─ B
T → J                     │  ├─ T
F → J                     │  ├─ F
J → H                     │  └─ J
                          └─ X
```

假如照着左边先处理 T，再把刚记录的 x 交给 F，F 就会读到自己从未执行过的加法。照着右边深入 T，再退回 B，F 看到的就该是进入 T **以前**的 x。要恢复先前的定义，给每个原变量准备一个栈正合适。

在树上从入口走到当前块，沿途看到的定义依次压栈。同块内按指令次序压。某个变量的栈顶，就是在这条祖先链上离当前读取最近的定义。退出子树时，撤回在该块压入的全部名字。

## 在前驱末尾填写 φ 的输入

什么时候填 φ 的输入？访问 H 时还没生成 J 的加法，访问 J 时 T 的栈又已经撤掉了。把决定的时刻换到**每个前驱的末尾**，困难就消失了。此时所有普通指令刚好翻译完，沿这条出边要传的每个值都在相应的栈顶。填进后继的表格，以后弹栈也不改这项记录。

下面逐步重放 [x 的改名记录](../../../../../examples/traditional/first/results/construction.txt)。两行分别列出 H、J 的结果和各自的两个输入。左侧是来源块，箭头后是从那里送来的版本。可以从“离开 T”往前后各走一步。

<RenameTrace />

有两个时间点很容易混淆。第二步 H 已经有了来自 A 的输入，栈顶却依然是 `v2.3`。直到进入 H 才压入 `v2.1`。同理在 F 填好 J 的第二个输入以后，栈顶依然是 `v2.1`，要等访问 J 才换成 `v2.2`。**预留一个名字、填写它的输入、让这个定义对普通指令可见，发生在三个不同的时刻。**

## 实现与改名时保持的不变量

以下是省去具体指令格式后的主体。`v` 是原声明或临时量的编号。递归调用只沿树边走，遇到控制流回边时填表即可。

```python
def visit(b):
    pushed = []
    for v, name in names[b].items():
        push(v, name, pushed)
    for inst in blocks[b]:
        args = read_inputs_from_stacks(inst)
        dest = fresh_result_if_any(inst)
        emit(b, inst, dest, args)
        if dest is not None:
            push(original(inst), dest, pushed)
    for j in succ[b]:
        for v, name in names[j].items():
            phis[j][name][b] = stack[v][-1]
    for child in children[b]:
        visit(child)
    for v in reversed(pushed):
        stack[v].pop()
```

在进入 A 之前先把形参入栈。指令的输入全部取完，结果才能压上去，尤其当左右两边有相同名字时。一块里连续三次给同一变量赋值，`pushed` 就要把它记三次。用集合去重只弹一次，兄弟子树里还会误见前两次赋值。

可以逐层检查这个过程。第一次来到某个块，父块的栈仍然完整，先访问过的兄弟都已经退栈。若两条路径带来不同的有效定义，上一节已在合流处给仍要使用的变量安排了 φ。压入块头定义后，每次普通读取就只需要沿祖先链找最近的定义。每处理一条指令，写入覆盖栈顶所代表的当前版本。到终结指令时，这个关系恰好适用于所有出边。退出前恢复原栈，下一棵子树也有了相同的保证。

最后，把两条 φ 和它们的使用者放到一起读。下面省略下标、地址检查和与 x 无关的指令，保留[实际输出](../../../../../examples/traditional/first/results/construction.txt)里的版本号。

```text
A    set v2.3 10
H    v2.1 = φ [v2.3, A], [v2.2, J]
T    add t6.1 v2.1 t5.1
     set v2.4 t6.1
J    v2.2 = φ [v2.4, T], [v2.1, F]
X    ret v2.1
```

运行时，H 从 A 进入就取 10，从 J 进入就接过一轮的结果。静态定义之间形成了一个环，构造过程却只遍历了一次树。到这里我们已经有了完整的 SSA。它和原程序是否相符，还可以故意改坏其中一格来检验。
