# 跨过程推理与静态信息的边界

《程序分析与优化》第 27–30 章。可以先试 `python3 contexts.py` 和 `python3 ifds.py`。前者找出一条从 A 进去、却把 0 交给 B 的路径，后者在有递归的图中把结果配回正确的调用点。如果要跟着课文从头做，从下面的内存效果开始。

请使用完整的课程实验包。解压后进入 `program-analysis/examples/program-analysis/calls/`。从仓库运行则进入 `examples/program-analysis/calls/`。主体只需要 Python 3.9+ 标准库。`inputs.py` 从同一个包加载前一组的 `memory/inclusion.py` 与 `../../traditional/toycc`。只取本目录会缺少这些依赖。

## 第 27 章　查一次写来自哪个参数

```sh
python3 effects.py
python3 graph.py
```

对着 [effects.toy](effects.toy) 先跟踪 ping 对 a 的写。它到哪一轮才变成 pong 对 b 的写？在 [effects.txt](results/effects.txt) 中找这项第一次出现的行。再把原序的递归调用改成换序，看看两份答案是否还相同。对照时保留原文件，建议用副本。

`effects.solve` 接收签名表、实际可见的函数体和可选的外部契约。`W1[0]` 代表可能经第 1 号参数写它的第 0 个元素，编号从零开始。星号代表未分辨的下标。`?` 是未知，`-` 是没有记录到数组内容读写。最后两行模拟取走 put 的函数体，以及额外提供一份接口声明。契约只校验形式，内容须有独立依据。

可以在本目录打开 Python，观察一个空读写集对应的实际调用。下面几行用的是课程原例。

```python
from inputs import compile_files, dump, run
from effects import solve, show

functions, bodies = compile_files("../memory/gather.toy", "effects.toy")
print(show(solve(functions, bodies)[0]["watch"]))
dump(bodies["watch"])
print(run(bodies, "watch", 7))
```

应能看到 `-` 和 `(7, [7], ['A'])`。第二项是外部操作的事件记录。末项是这里执行的本层块序列，不能从它直接还原完整的跨函数栈。数组实验可以使用 `inputs.View(cells, start, length)`，起点和长度都以元素为单位。复用同一个列表才有机会重叠。比较两次运行时请从同一初态分别构造视图。`run` 是直接解释执行，深递归可能耗尽 Python 调用栈。

[graph.txt](results/graph.txt) 来自两个独立的小模型。先看按地址与复制传播函数指针时 B 的候选在哪一轮出现，加入 C 后为什么多了一个。末两行换成递归的数对关系，输出每次严格增长后的大小。`base False` 没有正常返回，增长列表为空。

## 第 28 章　复查调用点与返回点

```sh
python3 contexts.py
```

[contexts.txt](results/contexts.txt) 中 `plain` 和 `stack` 分别在同一份图上忽略或检查栈。括号中三项依次是节点、传递值和栈。`paths` 只用于这个没有递归的例子。

`forwarders(depth,k)` 的 depth 是源程序中包装函数的层数，k 是保留的调用点数。先猜 depth 改为 3 时，何时能分开 first 与 second。`recursive(k)` 则对一个固定的递归程序求不动点，不截断其调用深度。两者的 `k=None` 都表示按输入建行。它们只适用于这里实参传递方式已经给定的两个模型。

## 第 29 章　逐行读 IFDS 的结果

```sh
python3 ifds.py
python3 values.py
```

[ifds.txt](results/ifds.txt) 的前三段分别是普通递归、增加新来源、去掉正常返回。`returns` 只看控制图。`reached` 表示从 main 有事实路径可达，普通事实集合为空时仍可能为真。`end` 给出从哪一项入口事实能推出哪些出口事实。末段 chain 的通知依次列出摘要是新是旧、调用点、外层入口事实、调用前事实和返回到本层的事实。

想单独检查 B 用了哪一行，可以在 Python 中打印下列对象。

```python
from ifds import relay, tabulate
p = relay()
facts, paths, ends, summaries = tabulate(p)
print(sorted(row for row in paths if row[1] == "B"))
print(sorted((b, sorted(out)) for (site,b),out in summaries.items() if site == "B"))
```

缓存里可以有 `clean → b`，但调用前未必有 clean。`summaries` 也不含旁路，需另看 `p.calls["B"].bypass`。比较 `relay(source=True)` 时先预测哪些行会变化。`tabulate(p,lifo=True)` 只改工作表顺序，不应改变最终四张表。

`Program` 的普通事实名须用字符串，`Λ` 保留给零事实。它接受有限事实集、每个过程的单入口和显式正常出口、普通关系和每次指向一个过程的调用。节点名全局唯一。关系中的零事实由 `relation` 自动保留，普通事实只有显式列出的边才会传播。求解器不判断分支条件，也不会替你证明某个给定的传递函数可以用这张关系表示。

中间两段 `R base` 把第 27 章的模 8 递归放到同一个求解器里。`residues(x,y)` 分别在 A、B 传入两个常量。先看 `p0` 的出口从 `r0` 增加到哪几项，再比较 `contexts.recursive(2)` 对相同输入的回答。`base=False` 只有递归，终点的 `reached` 也随之改变。要跟踪一项结果的来路，可先设 `log = []`，再调用 `tabulate(residues(), trace=log)`，检查其中 C 的通知。通知记录的是一次摘要使用，不能据此推断每条路径边都是新插入的。

[values.txt](results/values.txt) 按输入顺序列出各个值函数，`-` 和 `?` 分别为底和顶。最后一行用 0 与 2 说明先合流会丢失哪项信息。这是 IDE 值函数演算，不包含通用 IDE 求解器。

## 第 30 章　对比选中的代码和恢复的状态

```sh
python3 clone.py
python3 resume.py
```

[clone.txt](results/clone.txt) 前半打印四份 SSA。对比固定调用和变量调用的 `invoke`，再看同一个参数如何经过不同入口策略。`assume` 是反例。用接近有符号上限的输入时，比较正常结果和失败种类。

[resume.txt](results/resume.txt) 每行交付结果、最终存储、输出序列，随后标出走的路径或恢复帧。`restart` 和 `forget` 是故意写错的方案。先用索引为 1 的输入区分两种错误，再检查索引为 3 时最终失败是否足以区分它们。这个例子只使用精确整数，独立于教学编译器。

### 选做　重放 LLVM 14 的值剖面

```sh
python3 pgo.py
```

使用 Linux 上配套的 `clang-14`、`opt-14`、`llvm-profdata-14` 与 Clang 的 profile 运行库。Ubuntu 可检查是否装有 `libclang-rt-14-dev`。脚本会在临时目录编译并执行本目录的 [pick.c](pick.c)。先训练一批请求，只读回这批剖面，再让原版与提升版都运行两批输入。正常输出的最后两行都含 `612 992`。没有工具链时可直接读 [pgo.txt](results/pgo.txt)，对照 `used` 和 `final` 的调用指令、地址比较和分支权重。这里没有跑性能测试。

## 自检与独立实践

`python3 -m unittest test_calls` 检查参考实现，不依赖 LLVM。第 30 章的独立实践另选程序与查询。把自己的源文件放在实验副本里，`compile_files("my_program.toy")` 会从 `inputs.py` 所在目录读文件，构造并校验 SSA。也可以选择其他表示。请保留未改写的输入、对象关系、查询结果与见证路径，说明哪些判断仍然需要额外的接口信息。已有单测不承担独立实践的验收。
