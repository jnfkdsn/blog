---
title: 双向类型检查中的综合与检查
description: 同一个无标注函数，放在调用的不同位置，检查结果会改变。沿语法树追踪期望类型从哪里传入。
keywords: 双向类型检查、类型综合、期望类型、类型标注
updated: 2026-12-17
pageClass: compact-tables
---

# 双向类型检查中的综合与检查

```text
(λf:Int → Int. f 2) (λx. x)
```

右边的恒等函数没有参数标注。若只把 `λx. x` 交给上一节的算法，它在进入函数体之前就会停下来，因为不知道该把什么类型填进 x 的环境项。但我们刚刚算过左边的函数类型。它恰好要求一个 `Int → Int` 的实参。

既然调用者已经给出了要求，检查右侧函数时就可以直接假设 `x : Int`，再看函数体能否给出 `Int`。这个思路让一部分标注可以省掉，同时保留了局部检查的好处。

## 综合与检查两种判断的信息流向

把任务分成两种，使用不同的箭头记录**类型信息的方向**。

| 写法 | 已知 | 要做的事 |
|---|---|---|
| $\Gamma\vdash e\Rightarrow T$ | 环境、表达式 | **综合**出类型 T |
| $\Gamma\vdash e\Leftarrow T$ | 环境、表达式、类型 T | **检查**表达式能否满足 T |

这两个箭头都不表示求值。一个节点在接受检查时仍然可以要求子节点综合，例如比较一个变量的类型时就要查表。把两种方向组织成规则，得到**双向类型检查**。

在本节的语言里保留原有带标注的函数，增加无标注函数 `λx. e` 和表达式标注 `(e : T)`。带标注函数像以前一样综合出箭头。无标注函数只在已知期望箭头时直接检查。

$$
\frac{\Gamma[x\mapsto A]\vdash e\Leftarrow B}
     {\Gamma\vdash(\lambda x.\,e)\Leftarrow A\to B}
$$

若期望类型是 `Int`，这条规则就不能启动。已知期望是积类型时，检查有序对也能把要求分送给两个分量。例如检查 `(λx. x, 3)` 是否满足 `(Bool → Bool) × Int` 时，左分量马上获得了函数类型。

## 应用如何把综合转为检查

应用仍然先综合函数的类型，取出输入类型 A，接着让实参按 A 检查。

$$
\frac{\Gamma\vdash f\Rightarrow A\to B\quad\Gamma\vdash a\Leftarrow A}
     {\Gamma\vdash f\ a\Rightarrow B}
$$

对普通的变量、常量、应用等，如果收到了检查请求，可以先综合一个类型，再比较它和要求的类型。

$$
\frac{\Gamma\vdash e\Rightarrow S\quad S=T}
     {\Gamma\vdash e\Leftarrow T}
$$

开头的程序现在有了完整的检查顺序。先从左侧**向上**得到 `(Int → Int) → Int`。取出外层箭头的输入，**向下**交给右侧无标注函数。进入函数体后，期望结果是 `Int`，x 从环境中综合出的也是 `Int`。核对成功，整个调用综合出 `Int`。

在[检查器](../../../../../examples/programming-languages/semantics/core/typing_rules.py)里，`synth` 与 `check` 恰好在应用处互相调用。`check` 遇到无标注函数和有序对就分解期望类型，其他情形回到 `synth`。这一回即使表达式没变，`synth` 也只会对更小的子项提出新的检查请求，因而不会在同一节点来回打转。

## 标注放在何处才有用

把恒等函数移到函数位置。

```text
(λx. x) 2
```

应用规则的第一个前提要求从 `λx. x` 综合一个箭头。上面只有检查它的规则。虽然人能从 2 猜到 x 可以取整数，这套规则没有从右侧实参向左侧函数传递类型的途径。

可以给函数整体加一个标注，显式切换方向。

$$
\frac{\Gamma\vdash e\Leftarrow T}
     {\Gamma\vdash(e:T)\Rightarrow T}
$$

现在 `((λx. x) : Int → Int) 2` 就能综合出 `Int`。若把标注移到整个调用外面，写成 `((λx. x) 2 : Int)`，问题还在。检查调用时要先综合它，仍然会在函数位置遇到同一个障碍。

```bash
python3 types_lab.py check
```

[实验](../../../../../examples/labs/index.md#semantics)中 `bare` 和 `ascribed` 使用同一个无标注函数。接下来的 `left`、`annotated function`、`annotated call` 依次对应刚才三种写法。只有给函数位置加上标注的调用能通过。再把 `ascribed` 的标注改成 `Bool → Int` 试试。现在检查器可以进入函数体，却会发现 x 的实际类型与期望的结果不同。

双向规则的具体选择会改变需要标注的位置。这里的条件式会综合两支并比较。若希望一个接收函数的调用也能接受 `if c then (λx. x) else (λx. x + 1)`，可以增加一条检查规则，把期望的 `Int → Int` 同时传给两条分支。原来的实现没有这条规则。[Dunfield 和 Krishnaswami 的综述](https://doi.org/10.1145/3450952)讨论了怎样为不同语言选择这些方向。

[第 6 章](../inference/constraints.md)会让检查器暂时保留未知的类型，等读到更多用法再求解。若想先弄清带标注语言究竟能排除哪些运行时错误，可以直接读[第 7 章](../safety/progress.md)。
