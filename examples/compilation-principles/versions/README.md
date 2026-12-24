# 多版本编译与实现选择

[AI 编译通用原理第 16 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/specialization.html) · [第 17 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/source-cost.html) · [环境与版本](../../environments/README.md)

从仓库根目录或下载包解压后的 `principles/` 进入 `examples/compilation-principles/versions/`。保留相邻的 `storage/`、`transform/` 和 `tensors/`，它们提供视图、主机参数和 FX 模式匹配。`results/` 存放本章记录，本地生成物写进 `runs/`。使用默认的 Python 断言设置。

## 只用标准库，先做三次判断

使用 Python 3.10 及以上版本。

```sh
python3 dispatch.py
python3 plans.py
python3 cost.py
python3 read_samples.py
python3 -m unittest -v test_versions
```

1. [同样的形状](./dispatch.py)。下标从 0 开始。前三行都读逻辑坐标 (1,2)。前两行各自在哪个物理位置读到 0？第三行把第一份描述配给第二份数据。核对为什么同在位置 19 却读到了 4。后半段把两份数组的总长固定为 6，改变分界与步长。追到 `stale packed left` 错读的第一格。错误在带填充的 Python 列表中演示。[对照记录](./results/dispatch.txt)
2. [同样的图](./plans.py)。先预测交换 `yt` 和 `ty` 会不会改变函数名，再换 `readable`。在打印的 C 代码中圈出改变方案后会消失的写和读。可以单独执行 `python3 -c 'from plans import *; print(emit(choose("ty", False, 17)))'` 查看只写版本。[对照记录](./results/plans.txt)
3. [同样的频率](./cost.py)。把 AABB 与 ABAB 的准备次数、执行次数分开数。运行 `python3 -c 'from cost import replay; print(*replay("ABCBA", 2), sep="\n")'`，每行依次是请求、动作、从旧到新的缓存、本次用时、累计用时。把容量改成 3，先预测哪一项动作会变。[对照记录](./results/cost.txt)

[复算脚本](./read_samples.py)只读[已有的原始测量](./results/samples.txt)，无须本机有同一种 CPU。每个形状下按轮次记录版本、该次连续执行次数、总纳秒数。先按次数相除，再求中位数。找到 `128 1025` 那一段，比较逐轮相减与分开取中位数的结果。结尾还有拼接窗口的对照。[复算结果](./results/comparison.txt)中的 `calls` 还会在重算刚好开始获益的前后，各用三种候选选择一次。这里是假设通用版已备好的离线估算。形状不在记录里时保留通用版。可以在目录中运行以下片段，把预计次数改成 4175 再做一次。这个程序只为单输出、可读写、连续输入作打算，实际调用仍需检查实参。

```sh
python3 - <<'PY'
from pathlib import Path
from read_samples import load, recommend
from plans import emit
builds, trials = load(Path('results/samples.txt'))
print(emit(recommend(builds, trials, 2048, 17, 4176)))
PY
```

`separate` 用两列时间各自的中位数相减，`paired` 先用同轮通用版时间减重算版时间，再取中位数。2048×17 这一组在 4,200 次时，两种估算连正负号都不同。`recommend` 用第一种方法。

## 把计划变成实际可调用的函数

Linux x86-64、GCC，参考 `native` 环境。临时目录要允许载入共享库。

```sh
python3 native.py
python3 check_native.py
```

[宿主](./native.py)在单个会话中生成代码并保留函数。只接受非负步长的二维 X 和一行偏置视图，列数相等且为正，底层列表元素为 −8 到 8 的整数。单输出交一块连续的 FP32 数组，双输出按指定顺序交两块。`readable=False` 限制的是生成的计算过程。输入列表在调用期间保持不变。

先看[六次调用](./results/native.txt)。哪一次请求只换了结果顺序？哪一次保留顺序却不能用之前的专版？对照 [17 列双输出程序](./results/row_p17_save_yt.c)和 `runs/` 下的新文件。再看[接口检查](./check_native.py)。它跨行数、列数、七种步长、三种返回要求和两种读权限组合，把结果与独立逐行计算对照。另查缩短的存储、旧结果、偏置更新和错误参数被拒后输出是否改变。[运行记录](./results/check_native.txt)

若还装有 `torch-cpu`，可让图直接产生这个入口。

```sh
python3 compile_fx.py
```

[图编译程序](./compile_fx.py)从两次单独的跟踪拿到顺序不同的返回元组。顺着 `reversed_pair` 的 `add` 找到三个使用位置，再从[调用结果](./results/compile_fx.txt)辨认同一个 C 函数怎样交出两种次序。最后三张图中，`column` 改了轴，`wrong_edge` 改了归约的输入，`peak` 改了第二份输出。都应返回 `None`，调用方可以继续运行原函数。

### 推荐的方案真的执行了吗

继续用 PyTorch CPU 和 GCC，执行

```sh
python3 run_choice.py
```

[这个程序](./run_choice.py)读取随实验提供的计时记录，为 2048×17 输入分别按 4,175 和 4,176 次计划。两次都从只装有通用保存版的新会话开始，通过 FX 入口各调用一次，核对实际 C 函数名和全部结果。预计次数只参与选择，无须重复测量。

[对照记录](./results/run_choice.txt)里 `complete` 两行传了完整方案。从 `width only` 开始共用第三个会话，起初也只装有通用保存版。先看只传宽度时，函数名为什么变了，数值却没有变。接着看 `columns`、`width changed` 和 `two outputs`。这三次都推荐 4,176 次时选出的定宽重算版，分别改变输入排列、列数和输出数量。

两行 `write only` 固定同一份 2048×17 输入，输出都只许写。先传定宽重算版，它不读输出，仍可照用。再传 4,175 次时选出的通用保存版，它要从输出读回分数，入口就退回通用重算版。比较两行里 `recommend` 和 `ran` 后的函数名，区分哪个方案被采纳、哪个被替换。最后看只传一个偏置时，PyTorch 源函数和本实验入口各自接受什么。

## 独立观察 PyTorch 的版本选择

这项和上面的 C 生成器可以分开运行。使用 PyTorch 2.7.1+cpu 与可用的 C++ 工具链。它包含特定版本的内部接口。建议用新进程，首次编译需要一些时间。

```sh
mkdir -p runs
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
  TORCH_LOGS=recompiles OMP_NUM_THREADS=1 \
  python3 guards.py >runs/guards.txt 2>runs/recompiles.txt
```

[脚本](./guards.py)给每次后端请求编号，打印 `built` 累计次数、`ran` 实际编号以及 `sources` 捕获的包装代码数。第一组 `dynamic=False`，第二组 `dynamic=True`。先在[输出](./results/guards.txt)中找出宽度 19 实际运行了哪一份，再把宽度 1 代入首个动态包装的步长断言。还有哪些条件只能从[失败日志](./results/recompiles.txt)看到？这里日志去掉了进程、时间和本机路径。换版本可能得到不同的编号和诊断文字。

## 在本机重新测量

使用 Linux x86-64、GCC 和 GNU objdump，无须 PyTorch。基准会把自身绑定到可用集合中编号最小的逻辑 CPU。内存要能同时放下两张 2048×4096 的 FP32 表和编译器所需的空间。避免同时运行其他高负载任务。

```sh
mkdir -p runs
python3 measure.py >runs/measure.txt
python3 read_samples.py runs/samples.txt
```

[计时脚本](./measure.py)与复算程序共用[实验条件](./cases.py)。每组必须包含全部候选，每个候选的轮次从 0 到 12，重复次数在组内相同。`measure.py` 每写完一条记录都会换行。缺少最后的换行符时，即使末尾剩下的数字仍能解析，复算程序也会拒绝这份文件。缺组或漏掉最后一轮的某个候选也会在打印建议前报错。这些检查无法识别格式完整却被改过的数字。另试新形状时，在实验副本中同时保留新的 `cases.py` 和对应记录。[行驱动](./driver.c)先用整数检查每格，然后才预热和计时。每轮打乱顺序，每次连续调用同一个函数。`build` 在原始记录里用纳秒，汇总用毫秒，包含 GCC、载入与取函数，不含源码写入。`cal`、`held` 和 `windows` 的三项都是纳秒每次调用，依次为排序后的第 4、7、10 个值。先读汇总表头，`generic` 是通用步长保存版，未参加两个固定宽度方案的投票。[当次环境和结果](./results/measure.txt)

- [保存源码](./results/row_p17_save_y.c)与[保存版反汇编](./results/row_p17_save_y.txt)
- [重算源码](./results/row_p17_redo_y.c)与[重算版反汇编](./results/row_p17_redo_y.txt)
- [窗口程序](./windows.c)的每次调用产生整批窗口。`packed` 每批重新复制，空间已经分配好。计时不含窗口起点的构造。

先把自己的 `runs/row_p17_redo_y.txt` 和记录中的内层对读。若指令不同，重新追最后一格，不能沿用原地址。留存一次与你预测相反或两个版本非常接近的情况，说明要补什么证据才能作决定。各版本不要求达到指定的胜负或时间。

## 选做　让编译器交付行最大值

这道题用到第 8 章的 [`match`](../transform/fx_shift.py)、第 16 章的 [`recognize` 与 `lower`](./compile_fx.py)，以及本组的[选择器与代码生成器](./plans.py)和[调用入口](./native.py)。

<!-- #region peak -->

先进入 `versions/`，用未修改的程序运行下面的 Python 片段。这里使用 PyTorch 2.7.1+cpu，后面实际编译和调用 C 函数还需要 Linux x86-64 与 GCC。

```python
from pathlib import Path
import tempfile as tmp
import torch.fx as fx
import compile_fx as cc

gm = fx.symbolic_trace(cc.peak)
graph = gm.graph
with tmp.TemporaryDirectory() as d:
    session = cc.Session(Path(d))
    found = cc.match(graph)
    name = cc.recognize(graph)
    run = cc.lower(graph, session)
    print(found is not None, name, run)
    print(session.trace)
```

原版打印 `True None None` 和空列表。`match` 核对了三个计算节点及其连接方式。`recognize` 不支持这组返回边，`lower` 没有生成入口，也没有调用 C。这里尚未替你执行原图。

给这个编译器增加一种新的返回约定。`peak` 的第二个参数是长度为 N 的**列偏置**，每列可以不同。先给每列加上对应偏置，再沿每行求最大值。依次交回每格分数减去该行最大值后的差，以及每行的最大值本身。

- 输入 X 有 M 行、N 列。M 可以为零，N 至少为一。宿主用一行 `View` 传偏置。两个视图的步长非负，底层列表元素都是 −8 到 8 之间的整数。调用期间只读，只做 FP32 前向计算。
- 输出是两块可独立改写的连续 FP32 数组，逻辑形状分别为 `(M,N)` 和 `(M,1)`。调用者可以在返回后改写输入，保留任意一次的结果。
- `readable=False` 时，生成的计算只能写输出，不能从输出中取数。无论这个开关怎么设，调用者在返回后都可以读写两份结果。

在自己的副本里扩展编译器。让它从 FX 图的返回边识别新要求，选择一种合法实现，生成并实际调用 C 函数。至少支持一类非空输入，为其余合法输入安排明确的执行途径。原来的三种返回方式都要继续可用。是否值得生成专版，由你决定。无需跑性能基准。

交给同伴一条命令和一份能重放的短记录，让他查明下面几件事。

- **返回的是哪个值。** 从逻辑坐标取出输入，用独立执行的 `peak` 对照两份结果。测空批、一列和多列，自己找一组能揭露第二项接错的输入。分别修改两个输出，检查另一份、原输入和旧批次。
- **为什么这一版能用。** 对照一段生成的循环，指出每项输出在哪里写入、需要多少空间、哪个条件保证这次读取合法。改变一个条件，说明原方案是否还能用。
- **实际执行了什么。** 让连续与非连续视图、可读与只写输出交替出现。在同一个会话中穿插原来的双输出图。标出选中的方案、实际调用的函数和缓存命中情况，解释一次复用或拒绝复用的理由。
- **谁接手编译器拒绝的请求。** 换一张合法但仍不支持的图，展示外层如何执行原计算。另给一次违反输入约定的调用，确认它在访问无效地址之前被拒绝。保留这两条不同的处理路径。

<!-- #endregion peak -->

## 独立任务　两个窗口服务共用一份暂存区

<!-- #region scratch -->

服务有两组输入 A、B。每组由左右两段连续整数构成，总长均为 64，分界可以不同。每次查询给出组名和一串合法起点，按序返回宽度为 5 的窗口副本，允许重复和重叠。两次查询之间还可能替换某组的右段，长度不变。客户可以保留过去所有结果。整个服务可额外保留一份长 64 的拼接结果和少量描述信息。

设计一个跨请求的实现，和每次直接取数的参照程序对照。至少给出一对查询次数、每批窗口数和更新次数相同的记录，让按总频率作出的决策受到检验。检查一次更新后，既能读到新数据，又能拿到旧结果。分界取 0、64 时，空段仍是合法输入。

先写下你用来选择的成本假设和一条可能推翻它的记录。把用于决定策略的数据和最后用来检验的数据分开。可以只用 Python 和明确给定的操作价格，也可以另外测量。交付可重放的请求、每次响应的核对结果和你的判断。若计时，应说明是否把首次准备、检查、复制和更新都算进去了。

<!-- #endregion scratch -->
