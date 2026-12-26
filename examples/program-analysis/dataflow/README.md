# 程序分析实验 · 从执行到路径与方程

[第 1–5 章](https://jnfkdsn.github.io/blog/book/courses/program-analysis/) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/paths/practice.html) · [完整输出](./results/run.txt)

使用 Python 3.9 或更高版本和标准库。解压后进入 `examples/program-analysis/dataflow`。整组运行 `python3 lab.py`，结果可与 `results/run.txt` 直接对照。单独做一项时按下面的顺序选命令。

## 在图上重放一次执行

```sh
python3 lab.py trace 1
python3 lab.py collect
```

打开 [count.json](graphs/count.json)。`H.0` 是第一次比较之前，`H.1` 是分支之前。行首数字是已经走过的指令数。输入改为 2，再看 `H.0` 出现几次。为了阅读方便，`trace` 最多打印 80 个状态，截断时会明确提示。

[小步解释器](cfg.py)中的 `Graph.step` 一次只走一条指令。每个状态是 `(块名, 指令号, 局部值表, 最近定义表)`。两张表用排好序的二元组序列保存，便于比较和去重。终态用 `None` 作块名，第二项是 `("return", 值)` 或 `("overflow", 指令位置)`。从当前点走一次分支，源点和目标块就标出了所走的边。

`collect` 在指定输入上算到后继封闭，重复到达完全相同的状态就停止沿该状态展开。它和 trace 的截断行为不同。若还要登记新状态而默认的 10000 个状态预算已经用完，函数会抛出异常，不交出一个冒充精确解的前缀。用 [spin.json](graphs/spin.json) 可以遇到永不退出而状态闭包有限的情形。

## 自选观察点

在同一目录启动 `python3`，可以只改变入口或查询的变量。

```python
from cfg import load, collect
from lab import query
g = load("origin")
states = collect(g, [[True], [False]])
print(query(states, ("J", 1), "x"))
print(query(states, ("J", 1), "b"))
```

查询要求变量在该处已经定义。每一列分别是当前可能的值和最近的静态定义。`L.0`、`R.0` 是教材中 `dL`、`dR` 的实际位置，`arg` 表示形参。在 [origin.json](graphs/origin.json) 上试着只给一个输入，再把位置换成 `J.0`。要只比较普通状态，改用 `collect(g, inputs, history=False)`，此时最后一张表为空，不再通过 `query` 提取标签。逐步运行时对 `initial` 和 `step` 使用相同的 `history` 选项。关闭记录会清空所有来源。要恢复已经丢失的来源，需要从入口重放。

运行 `python3 lab.py checked`，再看[加一可能溢出的图](graphs/checked.json)。`J.0` 与 `J.1` 之间没有人写 `y`，却有一条带着 `y=9` 的前缀在加法处停止。图方程忽略溢出，仍保留那条路上的定义。

## 改动通知与检查方程

```sh
python3 lab.py queue
```

[求解器](equations.py)里每块只保存一份答案。`Reaching` 求出口的定义集合，`Live` 求入口的活跃变量。`System.rhs` 从当前表取输入，合并后交给块的传递函数。仅在从入口结构可达的块上求解。`spin` 中 B 不返回但可以进入，D 无法从入口进入。两者应分开对待。

先看 `synchronous` 与 `queue` 的求值次数，最后一轮同步扫描也要计入。`+` 是本次改变了整格，`=` 是重新算过但没变，竖线右边列出接下来要处理的块。`omit B->H` 是故意不发送 B 到 H 的依赖通知，原图和方程均未改变。`audit` 用最终表重算各右端，`-` 表示没有不一致。统计数字不含复核本身。

再单独运行 `python3 lab.py schedules`。仍然漏掉这条通知，只改变最初的队列顺序。`pops` 是实际出队序列，`audit` 列出末表违反的方程，`matches` 表示整张表与从底开始的同步迭代结果相同。对比 `EHBR`、`EBHR` 和 `HEBR`，找出 H 最后出队时它读到的是 B 的哪一版。同步迭代也使用相同的传递函数，这里对照的是调度。

## 分别沿路径计算

```sh
python3 lab.py paths
python3 lab.py zero
python3 -m unittest
```

[sum.json](graphs/sum.json) 与 [repeat.json](graphs/repeat.json) 各只有两种实际输入。`concrete` 来自解释器，`MOP` 将同一份 `Constants.transfer` 沿每条图路径单独应用，`MFP` 在块入口先合流。`CFG writes` 又用同样的路径枚举器计算定义来源。

枚举只用于小型无环图。生成器遇到重复顶点会抛出异常，要读完整个生成器才算枚举成功。到目标块时给出它的出口值，这两张图的查询点恰好在 `ret` 之前，返回指令只读不写。常量分析中 `?` 表示未知，`None` 是整点无贡献。默认分支不依据条件筛选。溢出在具体执行中立即失败，在常量分析里放宽为结果未知并继续，分析只覆盖正常路径上的取值，不证明不会出错。

[zero.json](graphs/zero.json) 只有一条路。`zero` 的 `sampled z` 只代表列出的输入。比较 `cfg.compute` 和 `Constants.transfer`，找出未知形参与字面量 0 相乘时第二个函数在哪里停止了推理。

## 读取自己的图

沿用传统编译原理的普通 CFG 交换格式，实例见 [四块图](graphs/count.json)。若手里有 workshop 的完整记录，取其中的 `graph` 对象交给 `cfg.Graph`。本组实现其中的纯标量子集。暂不接收 `call`、φ 和 SSA 交换文件，无需安装其他课程的代码。

若有[传统编译原理独立工程的 swap.json](https://github.com/jnfkdsn/blog/blob/main/examples/traditional/workshop/graphs/swap.json)，可以直接用其中的 `graph`。它在循环里交换两个数，不需要 `call`。这份跨课输入不在当前包中。两门课约定的查询位置不同，比较时先对齐下面三项。

| 约定 | 传统课 workshop 的 `reach` | 本课的 `Reaching` |
|---|---|---|
| 读取位置 | 块入口 | 块出口 |
| 块内第一条指令 | 1 | 0 |
| 形参定义 | 入口块的位置 0 | `arg` |

- `params` 依次列名字和 `bool` 或 `i32`。`entry` 没有前驱。`blocks` 的键是块名，每块在末尾有且只有一条终结指令。空的直通块只含 `["jump",目标]`。
- `["set",目标,值]` 复制。`add/sub/mul/lt` 依次为操作名、目标、两个整数操作数。前三种检查有符号 32 位溢出，`lt` 产生布尔值。右侧读取完再写目标。一个名字保持同一类型。
- `["br",条件,真目标,假目标]` 的两个目标不同，条件为布尔值。`["ret",值]` 返回 i32。输入参数和指令里的字面量要区分整数与布尔。
- 每次读取都要沿所有结构路径有定义。`Graph` 在结构可达块上检查类型和读取，在其余块只核对指令外形与跳转目标。实验采用可信的教学输入。

## 独立实践的交付

[为一次表达式移动查找依据](https://jnfkdsn.github.io/blog/book/courses/program-analysis/paths/practice.html)给出问题和判据。自选目录存放程序、输入图、查询点、判定依据和运行说明。可以导入 `Graph` 的 `blocks`、`pred`、`succ`，或自行读取 JSON。使用 `System` 时留意它目前怎样处理没有后继的块，自己的边界未必与 `Live` 相同。

保留一份独立于方程的证据。可在具体状态上用 `g.initial(args)` 取得起点，反复调用 `g.step(s)`，比较即将执行的指令和实际走过的边。若把同一状态从不同前缀抵达的历史合并，须说明是否丢失了正在检查的性质。提供的单元测试只覆盖随文工具，独立项目需要自己的验证。
