# 独立工程　从源码到目标文件

第 1–4 项见下文 · [第 4–6 项，CFG 与 SSA](./BRIDGE.md) · [第 7–8 项，优化与存储](./REWRITE.md) · [第 9–11 项，指令选择、寄存器分配与链接](./MACHINE.md)

从前端开始只需 Python 3.9+ 标准库。只做优化可运行 `python3 finish.py --case alias --trace`，只做寄存器分配可运行 `python3 finish.py --case pressure`。独立包保存固定输入、观察、验收工具和宿主。实现由你选择。最后一步会执行自己的汇编，需要 Linux x86-64、GCC 与 binutils。

**保留自己的工程。** `starter/main.py` 是空入口。可以把它复制到另一目录，在那里维护源码、提交与测试。从这里运行 `python3 check.py -- python3 /path/to/my-compiler/main.py`，后续换成 `bridge.py` 仍能调用同一入口。`fixtures/` 保存前端用例，`graphs/` 给出可直接接手的图，`checker/` 保存验收器共用的图检查与执行逻辑。这些文件都可以保持原样。


[项目全程](https://jnfkdsn.github.io/blog/book/labs/traditional.html) · [第 2 章起的课程目录](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/)

从零写前端，先读下面四项。已有前端或只想实现一个算法，直接打开[第 4–6 项，控制流图、数据流分析与 SSA 构造](./BRIDGE.md)。在本目录执行 `python3 bridge.py --case count --trace` 就能先看一次循环，不必实现词法和语法分析。两条路都用同一个空入口和同一套图。

先拿纸算一遍 `fixtures/cases.py` 里的 `INITIAL`。设形参 x 的初值为 10，条件为真。声明左侧的 x、初值里的 x 和下一行调用读的 x，分别在哪个时刻生效？到第四步，把这个判断交给你写的编译器检验。

这一段只做第 2–8 章语言的一个子集。目录里有输入、预期观察、检查器和一个空的 Python 入口，没有参考编译器。留一份自己的副本，把实现放在 `starter/main.py` 或自己的模块里。检查器只需 Python 3.9+。用其他语言时，把命令中 `--` 后面的部分换成你编好的程序。

```sh
python3 check.py --list
python3 check.py --stage scan -- python3 starter/main.py
python3 check.py --case binding --list
python3 check.py --case binding -- python3 starter/main.py
python3 check.py -- python3 starter/main.py
```

第一次只看用例。空实现运行第二条会报未实现，完成一组再选下一组。每例启动一个进程，标准输入为一个 UTF-8 JSON 对象，含 `stage` 和 `source`，执行时另有 `args`。标准输出只交一项 JSON 值，调试信息写到标准错误。语言本身的预期错误也要以状态 0 交回答案。检查器遇到不符返回 1，命令无法启动或单例超过 10 秒返回 2。只运行你信任的命令。

## 1　记号与位置　scan

先支持下面文法所用的关键字和符号。标识符以英文字母或下划线开头，后续可有十进制数字。按最长匹配切分，`returning` 是一个名字。跳过空格、制表和换行。报表中每个记号写成 `[种类, 起点, 终点]`，种类为 `id`、`num` 或关键字、标点原文。起点从 0 算，终点不计入，按解码后的字符计数，省略文件末尾标记。非法字符交回 `{"error":"lex"}`。

例如输入 `{"stage":"scan","source":"x + 1"}` 时，交回 `[["id",0,1],["+",2,3],["num",4,5]]`。交给语法分析器时仍要能取到原文。

## 2　表达式与树　parse

这一组给的是单个表达式，必须读到末尾。只在交给检查器时把表达式投影成下面的形式，内部可以保留源位置和括号。

- 整数字面量写作 JSON 整数，变量写作名字字符串。测试中的字面量都在 0 至 2147483647 内。
- 二元节点用 `[运算符, 左, 右]`，例如 `["+", "x", 1]`。乘法优先于加减，同级左结合，括号改变结合。`outside(e)` 用 `["outside", e]`。
- 多余或缺失的记号交回 `{"error":"syntax"}`。

## 3　声明与使用　bind

从这一组开始读一个完整函数。以下引号内是原文，方括号包围可选项，花括号表示可重复。

```text
function = "fn" id "(" "c" ":" "bool" "," "x" ":" "i32" ")" "->" "i32"
           "{" [ "if" expr "{" { stmt } "}" ] "return" expr "}"
stmt     = "var" id ":" "i32" "=" expr | id "=" expr | "outside" "(" expr ")"
expr     = term { ("+" | "-") term }
term     = atom { "*" atom }
atom     = id | num | "(" expr ")" | "outside" "(" expr ")"
```

`outside` 预先绑定，样本不重新声明它。同一层声明不能重名。新局部变量从初始化表达式结束后到本块末尾可见。条件为布尔值，算术、调用的输入输出、声明初值和函数返回值为 i32。赋值两侧类型相同。即使没有执行某个分支，仍要检查其中的名字和类型。

按出现顺序交回每处变量使用的 `[使用起点, 声明名字起点]`，包括赋值目标，不列声明自身、函数名和 `outside`。没有可见声明交回 `{"error":"name"}`，类型不合交回 `{"error":"type"}`。每个错误用例只有一种待诊断的问题。

## 第 4 项　从语法树生成可执行的控制流图

在 `run` 阶段，`args` 依次给 c 和 x。表达式从左到右求值，`outside` 先记录实参，再原样返回。每次算术检查有符号 32 位范围，溢出立刻终止，保留此前的调用。一次沿绑定树执行，一次用自己生成的基本块执行。两个执行器分别交回结果，例如

```json
{"tree":{"result":10,"calls":[7]},"cfg":{"result":10,"calls":[7]}}
```

若溢出，将对应的 `result` 换成字符串 `"overflow"`。把图、各条边上的条件和两次执行的记录随实现保存。检查器能发现给定输入的行为差异，无法分辨你是否真的建了图。用一份自己写的程序追踪两次执行，指出第一次读到不同值的位置，或解释每一次读取为何相同。

### 从执行记录到可复用的控制流图

保留这 18 个回归用例。`run` 只交运行记录。现在让 `cfg` 交出能反复使用的图，从[分支到循环，再到数据流和 SSA](./BRIDGE.md)。用另一份源文件和一张自己改过的图再试一次。

一维数组视图、重叠存储与越界另接[第一项阶段实践](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/first-compiler.html)。先学标量 SSA 可以暂缓这条线。完整编译器要把存储操作接回去，核对最终内存和错误前已经发生的效果。从[存储输入](./REWRITE.md)接入自己的程序，先查普通赋值。复合赋值的测试由自己设计。
