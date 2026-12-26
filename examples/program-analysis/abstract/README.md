# 程序分析实验 · 可检查的不变式和数值域

[第 6 章](https://jnfkdsn.github.io/blog/book/courses/program-analysis/abstraction/maps.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/machine/practice.html) · [实验中心](https://jnfkdsn.github.io/blog/book/labs/#program-analysis)

解压后进入 `examples/program-analysis/abstract`，保留旁边的 `dataflow`。下面的 Python 实验只需 Python 3.9 以上的标准库。只想看一次完整的求解与检查，直接运行 `python3 loop.py`。最后一项 LLVM 对照单独选做。

## 候选是怎样被拒绝的

```sh
python3 coverage.py
python3 checker.py
python3 checker.py inputs/true.json
python3 checker.py inputs/stride.json
```

[coverage.py](./coverage.py) 复用第一组的块图，在四元素全集上验证区间覆盖的两个方向。16 个具体子集乘以 11 个不同区间描述，共 176 项。再核对乘零、复制与差值的[结果](./results/coverage.txt)。

[checker.py](./checker.py) 固定检查下图。`table` 长度为 13，算术取数学整数。

```text
E -- i := 0 --> H -- i >= 10 --> R -- read table[i]
                |
             i < 10
                v
                B -- i := i + 4 --> H
```

JSON 的 H、B、R 都表示执行该点操作之前的状态。`[]` 是空集。`[lo,hi]` 是闭区间，一端的 `null` 表示在那一侧无界。`[lo,hi,r,m]` 还要满足模正整数 `m` 余 `r`。单点写成相同的上下界。检查器分别检验入口、两条守卫边、回边和读取，每项最多报告一个违反条件的前态。

不带文件名时并列显示[五份候选](./results/checker.txt)。指定单个文件时，候选通过返回状态 0，未通过返回 1。`true.json` 取真实的循环头上界，却在回边被拒绝，这是预期结果。用 [interval.json](./inputs/interval.json) 替换它，观察失败发生在哪里。再读 [stride.json](./inputs/stride.json) 的两个步长。即使候选含无穷端点，也只需查端点和相邻解，原因见[第 9.3 节](https://jnfkdsn.github.io/blog/book/courses/program-analysis/strides/reduction.html)。

## 从循环求解器取出证据

```sh
python3 loop.py
```

[loop.py](./loop.py) 有两个入口。`heads` 把一圈合成一个函数，比较延迟和阈值。`Loop` 给第一组的工作队列提供三条方程，先用区间，再用[区间与同余的约化积](./domains.py)。[记录](./results/loop.txt)前半是上界变化和一次收窄，后半列出 H 每次变化，把最终值交给同一个独立检查器。

可以改 `heads` 的限制、延迟、阈值和预算。`limit=None` 允许一直增长，普通迭代超过预算会报错，避免把未完成的前缀当作解。检查器和 `Loop` 仍固定使用原来那张图。若变更被检查的程序，必须同步修改检查的具体边。

## 先合流还是先传递

在同一目录下运行 `python3 compare.py`，对照[程序](./compare.py)和[两张表的输出](./results/compare.txt)。花括号列出全部整数，方括号给出闭区间，`inf` 表示没有有限上界。两段程序都从 0 开始，H 是测试前，B 是更新前，R 是读取前。

第一张表用加四的循环比较收集语义、最小覆盖、MOP、MFP 和立即拓宽的结果。跟到 `path_intervals`，留意传给下一轮的是本条路径上的 `b`。在 `Loop.rhs` 里却会读出合流后的整格。`layers` 最后用原方程检查拓宽的结果。

第二张表改用 `i < 7` 和 `2*i + 4`。`Class(r=0, m=4)` 代表 4 的所有倍数。`after` 在两个分析各自停止后逐点取交，`product` 在求解时就调用 `restrict` 和 `combine`。对照 B 和 R，找出哪一次乘法的输入上界由 6 变成了 4。这里只枚举最终有限集合来显示结果。第一张表的 `checker.py` 检查的是加四程序，无法用来验证这条乘法边。

## 一张关系图和几种分区

```sh
python3 relations.py
python3 partition.py
```

[差分约束](./relations.py)的每条边 `(u,v,c)` 代表 `v-u <= c`，O 固定为零。`State` 构造时先闭包，矛盾时抛出 `NegativeCycle` 并携带输入边路径。[对照](./results/relations.txt)中两条反向边只差一，接着比较更新 y 的两种写法。以 `State("zyx", ...)` 创建时三个变量各为单字符。长名字用字符串列表。最后两段从同一个初始矩阵出发，分别把闭包和未闭包的拓宽结果留作下一轮的旧表。`alternating` 只打印四轮前缀，终止与否由[第 10.4 节](https://jnfkdsn.github.io/blog/book/courses/program-analysis/relations/joins.html)论证。

[分区程序](./partition.py)先取得已知输入的全部形状，再对一处合流单独实验。只枚举小矩形，每组最多三个不同顶点。`summary` 返回组数、各组覆盖的不同数对总数和其中违规的点。看[分组结果](./results/partition.txt)时要另外核对这些点哪些真的来自输入。`real` 只表示在给定版本的完整输入表中找到了同一对值。

## 定宽运算与已知位

```sh
python3 words.py
python3 -m unittest test_abstract
```

[words.py](./words.py) 首先显示阈值、算术模型、出口、退出值或重复值或溢出前的旧值、尝试加法的次数。四位运算对两个独立位模式枚举实际操作数，检查加法精度和乘法覆盖。覆盖检查使用显式条件，即使启用 `python3 -O` 也会执行。[结果](./results/words.txt)中的 `known` 累加每对输入得到的确定位数，`exact` 统计结果模式与最佳模式完全相同的次数。

选做的 [known_llvm.cpp](./known_llvm.cpp) 使用 LLVM 14 开发包和 Clang 14，在 CPU 调用 Support 库。其他版本可能要调整函数签名。

```sh
clang++-14 $(llvm-config-14 --cxxflags) -std=c++17 known_llvm.cpp \
  $(llvm-config-14 --ldflags --libs support --system-libs) -o /tmp/analysis-known
/tmp/analysis-known
```

[参考输出](./results/llvm.txt)逐行区分独立输入与同一个定义良好的值。平方只枚举相同的具体输入。测量对象是库函数在四位模式上的返回掩码，未测整条编译流程或优化耗时。

最后的[独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/machine/practice.html)换了控制流和步长，需要自己决定候选、证据格式和检查条件。
