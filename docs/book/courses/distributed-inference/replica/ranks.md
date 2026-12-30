---
description: 在一台机器上运行两个 CPU 工作者，区分操作系统进程、组内编号、设备和模型副本。
keywords: rank、world size、Gloo、process group、进程组、设备
updated: 2026-12-30
pageClass: compact-tables
---

# 从启动进程到写出一条响应，读懂秩和进程组

在一个终端运行下面的程序，操作系统会看到一个启动进程和两个执行模型的 Python 进程。通信库给出的组大小是 2。这次请求使用的模型副本数是 1。三个数字都正确，它们数的是不同对象。

从[实验包](https://jnfkdsn.github.io/blog/examples/labs/distributed-inference.zip)解压后进入 `examples/distributed-inference`。没有安装 PyTorch 时，先用 Python 3.10 以上的标准库读双进程留下的[小模型记录](../../../../../examples/distributed-inference/results/fixture.json)。

```bash
python3 read.py fixture
```

装好[CPU 环境](../../../../../examples/distributed-inference/README.md)就可以自己生成。请给 `--out` 一个还不存在的目录。这里只计算新结果，不运行参照模型。

```bash
python run.py --out runs/first --generate-only
```

## 秩给一次通信中的参与者编号

[启动程序](../../../../../examples/distributed-inference/run.py)给两个子进程传入相同的临时文件路径和不同的整数 0、1。每个进程有自己的 Python 解释器、参数字典和缓存。每个工作者中的 `ReplicaShard` 只保存该进程的分片。两边先各自准备权重，再在[工作进程](../../../../../examples/distributed-inference/worker.py)中建立默认进程组。

```python
dist.init_process_group(
    "gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2,
    timeout=timedelta(seconds=60),
)
```

进程组约定哪几个人一起通信。**秩**（rank）是进程在组里的编号。这里默认组包含全部工作者，`world_size` 就是它的成员数。启动程序没有加入组。临时文件让两边找到彼此，后续张量通信交给 Gloo。两边要为同一次操作交出相容的张量。让一边在选择前退出，另一边就无法独自收齐候选。[PyTorch 进程组源码](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/distributed/distributed_c10d.py)还区分了默认组的全局秩和子组内的秩。

例如把全局秩 0、1、2、3 分成两组，第二组按 2、3 排列。全局秩 2 在这个组里的编号是 0。若按组内顺序分词表，它就该拿前半。用全局秩 2 去取第三片，会直接越界。操作系统分配的进程号更不适合作权重下标，重启后它可能完全不同。

## 哪个进程使用哪张卡，是另一项分配

这里每个工作者都在同一台机器的 CPU 上算，既没有设备 1 号卡，也没有跨卡链路。到了两台各有两张卡的机器上，可以让全局秩 0、1 在第一台，2、3 在第二台。若每个进程都能看见本机两张卡，两台机器上都可各有一个工作者使用本地设备 0。改变可见设备列表还会改变本地编号的含义。只记一个 `rank=2` 无法复原放置方案。

这个区分让我们在一台机器上也能做有意义的验证。两个进程不能借对方的普通 Python 变量完成计算。少交换了一份结果，会影响真实的下一步输出。但它们共享主机内存带宽，本次运行时间不能拿来估算多卡加速比。

## 两份计算记录怎样对应一条输出流

打开 `runs/first/free0.json` 和 `free1.json`。小模型只有 17 个词元，秩 0 负责编号 0 到 8，秩 1 负责 9 到 16。提示为 8、12、5。下表列出同一轮两个本地候选的**全局编号**。

| 已输入长度 | 秩 0 提名 | 秩 1 提名 | 输出 | 随后送回两侧 |
| ---: | ---: | ---: | ---: | --- |
| 3 | 5 | 16 | 5 | 5 |
| 4 | 5 | 16 | 16 | 16 |
| 5 | 6 | 10 | 6 | 6 |
| 6 | 6 | 10 | 10 | 到此停止 |

前两轮提名相同，分数却变了。第二轮胜出的是秩 1 拥有的词元 16。两个进程的第三次输入都必须是 16。对照 `stream.jsonl`，输出只有四条，正好和任一侧的四次选择对齐。程序用固定步数停止，这个随机初始化的小模型只用来观察分工，没有学习过自然语言。

到这里，我们用“负责前九个词元”说清了词表。但两边第一次下投影的结果却都是八个数。它们是否也能像词表一样顺次拼接？下一章从一张两列的矩阵算起。
