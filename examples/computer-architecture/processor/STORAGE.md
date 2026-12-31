---
description: 比较已提交的地址、阻塞缓存接入后的流水记录和另给依赖的并发请求，检查分块何时节省时间。
---

# 教学处理器 · 缓存与主存请求

同一次因组冲突而未命中的访问，在更换布局后可以变成命中。若改的是循环，处理器为此付出了多少额外指令？要回答这两件事，可以先从一份输入进入三个实验，再决定自己的研究需要哪种模型。

[下载教学处理器实验包](https://jnfkdsn.github.io/blog/examples/labs/processor.zip) · [前一阶段的流水机](./PIPELINE.md) · [第 16 章](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/storage/array.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/storage/practice.html)

解压后进入 `examples/computer-architecture/processor`。使用 Python 3.10 或更新版的标准库。以下命令不需要交叉编译器、仿真器或设备。计时单位是模型的拍，未测量本地主机的缓存。

## 从一次两项求和进入三种观察

```sh
python3 pipeline.py sum
python3 storage.py image --image sum --detail
python3 storage.py stride --detail
```

第一条沿用旧端口，当拍回应。初始的 3 和 5 在同一行，输出在 `0x2300`。第二条把 16 B 一行、四组一路、写分配加写回的空缓存接进同一台五级机。查找当拍获准，命中可以同拍回应，取一行另等六拍，必须先写回脏行时再加四拍。取指仍走独立端口。

| 记录 | 最先可以核实什么 |
|---|---|
| `--detail` 的查找 | 第 6 拍在地址 `2000` 请求第一笔数据，`tx` 从 0 开始。地址按十六进制写，块号按十进制写。`distance` 是全局复用距离，首次访问用 `None` |
| 后面的下层传输 | 第 12 拍完成第一行填充。下一次加载读 `2004`，同一行直接命中。第 32 拍完成输出行填充 |
| 最后一行 | `committed=15`，`a0=8`。运行中与下层交换 `traffic=32` B，返回后另需 `drain=16` B 才让下层拥有新值。`plain=23`、`cached=35` 均数到最后提交。`terminal=38` 含结束标记到 W 的时间 |

第三条保留[求和机器字](./images/sum.json)，把输入改成五个数并改变字节步长。三次都要提交 30 条，返回 20。先只核对五个加载，再把输出的写分配和排空算进去。`traffic` 含程序运行期间的填充和脏写回，只算数据载荷。`drain` 不计入拍数。

[入口](./storage.py)里的 `experiment` 做了两次真实的指令执行和一次固定次序重放。旧机提交的成功数据访问送入 [replay](./memory/cache.py)，得到命中、读数与归因。这条路径没有时间。另一次让 [阻塞端口](./memory/blocking.py)在 M 收到请求，实际执行填充、写回和等待，再与重放逐次对照。若要研究**多笔未命中同时存在**，请看下面的独立请求源。

## 写入、逐出和失败请求

```sh
python3 storage.py policies
python3 storage.py image --detail
python3 storage.py image --detail --fail 2 0x2040
python3 storage.py image --layout 2 2 16 --detail
```

第一条在相同初始内存上执行两写两读，取自[写策略一节](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/storage/writes.html)。`policies` 比较四种组合，只重放，不套用流水机周期数。`fill` 是整行读取，`writeback` 是整行送出，`write` 只统计写使能覆盖的字节。`cycle=null` 表示没有赋予传输时刻。

后三条运行 [evict.s](./images/evict.s) 的[已链接映像](./images/evict.json)。默认机器在第 11 拍向 `2000` 提交 42，读邻字得 5。编号 2 读 `2040` 导致第 17 拍向旧地址写回，第 23 拍取得新行。最后再读 `2000` 得 42。两笔下层传输的父事务都是 2。

`--fail` 指定数据端口的事务号和字节地址。第 13 拍编号 2 读 `2040`，端口接收请求并在同一拍返回错误。详情标作 `error`。这笔事务已经结束，不用重试，也没有对应的成功提交，不计入 `accesses` 或 `misses`。输出 `status=response`，`committed=2`，最后提交在 13，故障在 14。排空前旧行仍为脏。用 `--layout 2 2 16` 把四个位置改成两组两路，比较最后一个读的来源。不要从命中节省的拍数推断路数改变后的时钟周期。

`simulate` 的第二个返回值是端口。想观察中途状态，可以在本目录的 Python 中运行

```python
from platform32 import load
from memory.blocking import simulate

for t in (10, 11, 17):
    run, bus = simulate(load("evict"), limit=t)
    print(t, bus.cache.snapshot()[0x2000], bus.cache.lower[0x2000])
```

此处只读最低字节，依次应为 `3 3`、`42 3`、`42 42`。`snapshot()` 不会造成命中、填充或 LRU 更新。执行到观察上限可能有未完成请求，`status=limit` 不能当作正常结束。只在正常结束或报告故障后由入口显式排空。

## 改变布局、块高和填充时间

```sh
python3 storage.py matrix --matrix 4 4 64 4 --detail
python3 storage.py matrix --matrix 4 4 64 1 --service 8 4
python3 storage.py matrix --matrix 4 4 68 4 --layout 1 4 16
python3 storage.py matrix --matrix 5 3 20 2
```

`--matrix` 依次是总行数、列数、字节行距、块高。每一行紧密放置 4 B 元素，行距为 4 的倍数，至少容纳全部列。矩阵从 `0x2000` 开始，在 4 KiB 数据区内依逻辑行序填入 1、2、3……。行列均为正，块高从 1 到总行数。每块逐列求和，最后一块可以短一些。[汇编](./images/columns.s)和[映像](./images/columns.json)不因参数变化而重编译。第四个例子执行十五次读取，返回 120。

`--layout` 依次给组数、路数与每行字节数。行宽要含整数个字并整除 4096。`--service` 依次给填充、脏写回的额外拍数，均为正整数。三个运行入口 `image`、`matrix`、`stride` 共用这些选项。`image --image` 也能接收自己准备的 JSON，格式和指令范围见[整机手册](./MACHINE.md)。仅详细检查时才需要加 `--detail`。若程序没有在 20,000 拍内给出终止事件，入口会报告超时。

## 单独研究并发、行缓冲和返回通路

```sh
python3 storage.py groups
python3 storage.py banks
python3 storage.py stream
python3 storage.py chains
```

这些命令不运行五级机。[请求模型](./memory/requests.py)以完整块号为输入，时刻从 0 开始。`groups` 比较每项能等待多少读者、共能等待多少不同块。`banks` 改变通道和每通道的存储体。两者都给出以下记录。

- `visits` 按请求编号列出前驱已满足并已释放的时刻 `ready`、实际接纳 `admit`、查找结果 `kind` 与完成 `done`。`stalls` 统计该项已被选中却因资源不足而被拒的次数，没轮到自己的等待不在此列。
- `fills` 按分配顺序给出每个新缺失。`enter` 为建项，`start` 为开始准备，`ready` 为数据可传，`send` 为获准使用通道，`done` 为传完。`targets` 是同一填充负责唤醒的请求编号。这里的 `ready` 与读取地址就绪是两件事。

`stream` 比较固定准备时间下的表项总数，`chains` 固定二十项改变前驱。每个编号读取不同块，行宽按 64 B 计吞吐。已有记录还可以改成自己的小试验。

```python
from memory.requests import Request, Service, issue

reads = [Request(0), Request(0), Request(1, after=(0, 1))]
visits, fills = issue(reads, Service(entries=2, targets=2, latency=6, burst=2))
print([(v.kind, v.admit, v.done) for v in visits])
print([f.targets for f in fills])
```

前两个请求合并，时刻 6 都完成。第三个等到两者都完成才可申请。`after` 引用本列表中更早的编号，`release` 另设最早就绪时刻。每拍先收回完成的表项，按可传时刻、建项时刻给空闲通道仲裁，再尝试接纳一笔编号最小的就绪请求。失败后本拍不再试别的。每个表项保留到传完。已填入的行不逐出，后来的命中花一拍。缓存查找只模拟读，不取真实数据，不判断地址是否来自某个程序。

`banks=0` 时，每个新缺失无需等待存储体，准备时间是 `latency-burst`，必须为正。`banks` 为正时改用每存储体的预充、激活和列访问时间，`latency` 不再参与。存储体可把完整数据交给该项暂存后立即准备下一笔。`channels` 个通道各有独立总线。块号先对通道数取余，商再对每通道存储体数取余，剩下的商按每行 `columns` 块区分行和列。各时间和数量是有限模型参数。

## 从两次矩阵执行取出第一列的四次填充

在[第 20 章的最后一个对照](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/storage/tradeoff.html)中，第一个数是阻塞机最后提交的拍号。另将四次填充的块号交给双存储体，省去它们在流水机里的到达时刻。这里每个请求没有前驱，最早在时刻 0 就绪。

```python
from storage import experiment, matrix
from memory.requests import Request, Service, issue

for pitch in (16, 80):
    _, run, bus, _ = experiment(matrix(4, 4, pitch, 4))
    blocks = [t.address // 16 for t in bus.cache.traffic if t.kind == "fill"]
    visits, fills = issue([Request(q) for q in blocks], Service(banks=2))
    print(run.last_commit, [q - 512 for q in blocks])
    print([f.path for f in fills], [v.done for v in visits])
```

基址所在的块是 512。打印时减去 512，模型仍用原块号。行距 16 B 时最后两笔为 `hit`，到 22 完成。80 B 时最后两笔为 `conflict`，到 23 完成。这两个标记来自 DRAM 行缓冲。它们在缓存里都是未命中。

## 重建记录与检查边界

```sh
python3 check_storage.py
python3 storage.py samples > my-storage.json
```

[检查程序](./check_storage.py)核对替换、掩码、脏写回、末块、故障、返回仲裁和[插图数据](./results/storage.json)。两项负面对照分别让写在回应时提前可见，以及在数据仍正确时漏掉一条写回记录。两种错误都应被检出。若自己改变了时间模型，请另存预测和轨迹，保留原记录作为参照。

安装可选工具 LLVM 14 与 LLD 14 后，还可以从源文件另行链接，比较新文件与随书 JSON 中的 `text`。

```sh
python3 tools/link.py images/columns.s --state images/columns.json --out new-columns.json
python3 tools/link.py images/evict.s --state images/evict.json --out new-evict.json
```

下一步请独立完成[区分容量、映射与请求并发的限制](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/storage/practice.html)。保留自己选定的输入和预测，现成记录只用来验证工具是否工作。
