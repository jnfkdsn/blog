---
title: 系统演进、版本迁移与有限空间研究
description: 从逐行归一化、旧二进制与模型迁移走到原生原型和八项候选的实测复算。
outline: [2, 3]
---

# 系统演进、版本迁移与有限空间研究

[架构课](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/) · [下载整课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [独立结课设计](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/evolution/practice.html)

先用本地的 Python 3.10+ 标准库，保持断言开启。从完整解压的目录运行。每一组都可以单独做，后面的命令都在同一个目录。

```sh
cd examples/compiler-architecture/evolution
python3 rows.py
python3 study.py
```

第一条实际计算短行，第二条重读已经记录的 CPU 样本。需要换机器重测时再准备 C 编译器。正课四组实验不依赖 MiniTensor。

<a id="第-30-章-把最后一列换掉"></a>

## 第 30 章　改动末列权重，检验 Softmax 的跨列依赖

[rows.py](./rows.py)的 `scores` 先计算点积和偏置。只把末列的权重由 0 改成 2，检查第一列的概率。再看把两列独立归一化得到的两个 1。`execute` 中的库是能力模型，和通用路径共用参照计算。另一份 `in_place` 用一个可覆写的输出区。对照[运行记录](./results/rows.txt)时，区分选择规则、覆写与求值次序三项不同的判断。

短行取分数集合 $\{-2,0,3\}$，长度一到六，共 1092 行。对于每行，检查两种返回方式、修改概率后分数仍可见，以及分别缓存零项、半行和整行时获胜类别、概率和访问下标。数学函数沿用运行主机，极小的舍入差异以本机为准。

<a id="第-31-章-两个可以分开做的迁移实验"></a>

## 第 31 章　旧二进制兼容与 ONNX 模型迁移

**旧二进制。** 在 Linux x86-64、glibc 和 `cc` 可用时运行。

```sh
python3 upgrade.py
```

[构建脚本](./upgrade.py)把[旧调用者](./caller.c)只链接一次，给它换三种由[同一份 C 文件](./prob.c)编成的库。检查[旧符号消失的位置](./results/upgrade.txt)和加入包装后以十六进制打印的六个结果。生成文件放入临时目录。想自己观察装载器时，从脚本中找到那一次设置 `LD_LIBRARY_PATH` 的子进程，避免修改整个终端的库搜索路径。

**保存的模型。** 这组可选。作者使用 Python 3.12、ONNX 1.18.0、ONNX Runtime 1.22.0 CPU 和 NumPy 1.26.4。在独立环境中运行。

```sh
python3 -m venv runs/onnx
runs/onnx/bin/python -m pip install numpy==1.26.4 onnx==1.18.0 onnxruntime==1.22.0
runs/onnx/bin/python migrate.py
```

[脚本](./migrate.py)在内存中分别构造 11、直接声明为 13、经版本转换升到 13 的三份图。每份先经 `checker.check_model`，再交给 CPU 执行。第一项和转换后的节点列在[输出](./results/onnx.txt)中。非均匀输入另以相对容差 $10^{-6}$ 检查转换前后，不能由此推断所有模型均可自动升级。

## 第 32 章　把重读权限交给原生宿主检查

如果终端拒绝一个请求，先问它已经消费了几个分数。用一个新的输出目录生成并运行两种实现。

```sh
python3 specialize.py runs/terminal
cat runs/terminal/program.inc
runs/terminal/winner
```

[生成器](./specialize.py)只处理两种宽度的已知公式。对读 `compiled_6` 与 `variants_6`，在[宿主](./machine.c)中定位计划合法性、首次读取和写回。第一组输入中矩阵全零，偏置给出分数。后续改变权重。33 轮输入（权重按周期重复，合计 14 份不同权重）、两种宽度、两种访问权限、两档容量、两种执行方式，共 528 次尝试。[记录](./results/winner.txt)只展开第一组。拒绝时要求下标 −1 和概率 −2.5 都保持不变，且没有读取分数。允许第二次读取时，用分数源的调用数核对重算量。上游单次消费语义由程序模拟，未连接实际传感器。

同一次运行还单独检验 `six_once`。这一入口只处理六列流，允许保存最大值和当前输入。对 `−DBL_MAX、−37、−0、+0、1、DBL_MAX` 的全部六列组合，先以零格请求，检查拒绝没有消费输入。再以四格请求，用另一份完整分数数组核对最早获胜列和概率的双精度位型。它不计入前面两份实现的 528 次。

## 第 33 章　按原始计时重建一次选择

先看 [product.c](./product.c) 中 `PACK`、`COL`、`FOUR` 三个开关。编号依次给出它们的值。先从[原始样本](./results/study.json)挑一张图，把 `pilot` 中本策略三项的最小值圈出来，再看 `audit` 和 `repeat`。各轮时间单位是纳秒，计五次完整调用。`build` 则是每份候选一次构建与装载的时间。两种策略各自的名单和顺序写在 [study.py](./study.py) 顶部。

- `start` 用于讲解，`row` 和 `column` 是留出的两张图。选择规则固定，留出图仍允许三次试跑。
- `audit` 每轮测八份，供穷举比较。`repeat` 只测当时选中的编号。两边选中相同程序时，每轮只有一份记录。
- [复算表](./results/table.txt)中 `loss` 三列的单位为每次调用的纳秒。`prefix` 用 150 毫秒截止时间回放每种策略。三组请求数量是场景设定，累计时间按顺序执行估计。
- 复算会检查图、轮数、每轮候选集合和正整数时间。没有检查计时器准确度，也不把一次构建当成稳定均值。

**重新测量。** 作者环境为 Linux x86-64、AMD Ryzen 9 7945HX、GCC 11.4.0，使用 `taskset -c 2` 限制到一个逻辑 CPU。重测时选择本机允许的核。需要 `cc`、能装载共享库的临时目录和新的输出文件名。

```sh
mkdir -p runs
python3 study.py --measure runs/local.json
python3 study.py --read runs/local.json
```

程序按图编译八个动态库，各用独立的整数参照检查一次输出，随后分轮打乱执行顺序。计时含 Python 经 ctypes 调用、两个乘法及所选的打包，不含分配和逐项核对。数据反复使用，未模拟不同工作集的缓存状态。首次构建、操作系统调度和频率变化都会影响样本。请保留本地的反向结果。若要判断策略能否稳定选对，重新运行整个测量过程比反复读同一份计时更有用。

**重新作出选择。** [后续五轮](./results/restarts.json)来自五个新进程。运行 `python3 restarts.py` 后看最后五行。每张图先列固定布局交付的编号，再列保留两种布局交付的编号。末列为两张留出图合计的准备费用之差，单位毫秒，取固定减保留。[重试程序](./restarts.py)也能用 `python3 restarts.py --measure runs/five.json` 连续重建五次，需要预先建立 `runs`，使用新的文件名。它不会把旧样本并入本地重测。

**合看六轮。** 运行 `python3 restarts.py --initial results/study.json`，最后三行与[逐轮结果](./results/layout.txt)相同。`010:11.0670` 表示这一轮复查中 `010` 的中位耗时最低，固定行布局的最佳候选比它慢 11.0670 微秒。要重算自己的实验，给 `--initial` 和 `--read` 分别指定同一条件下的首轮与后五轮，避免混用两台机器的记录。

[回到结课研究](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/evolution/evidence.html) · [独立设计委托](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/evolution/practice.html)
