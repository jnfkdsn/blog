---
description: 用同一份机器字比较多周期与五级流水，追踪一次旁路、一次存储失败与每一条正常提交。修改机器时沿用独立的指令参考。
---

# 教学处理器 · 五级流水与按序提交

求和程序第一次读到 3 时，紧随其后的加法已经等了一拍。这一拍在哪里产生？如果端口还要再等三拍，旧的写回会不会跟着重复？下面的实验把五级状态、操作数、端口握手和提交事件放在同一行。

[下载教学处理器实验包](https://jnfkdsn.github.io/blog/examples/labs/processor.zip) · [前一阶段的映像与工具](./MACHINE.md) · [接入数据缓存](./STORAGE.md) · [第 11 章](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/overlap.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/practice.html)

<a id="先让同一个程序跑两遍"></a>

## 用同一份求和程序对照多周期机与五级流水机

解压整包，在有 `examples` 的目录下开始。所有现成程序只需 Python 3.10+ 标准库。下面的源码链接便于查阅，单独下载一个文件无法运行整机。

```sh
cd examples/computer-architecture/processor
python3 machine.py sum
python3 pipeline.py sum --window 5 8
```

两条命令都运行[这份求和映像](./images/sum.json)，各自核对[指令参考](./spec/reference.py)。多周期机逐条完成，五级机同时处理几条。五级机第 5 拍 3 号加载在 X，4 号加法在 D。第 6 拍 X 为空，3 号在 M 读数据。第 7 拍 3 号在 W，4 号在 X。对照这一行的末尾。

```text
x5=0/RF x6=3/W3  #2 1008->100c x6=00000003 R[2000]=00000003
```

加法从寄存器堆读到累加值 0，另一个输入直接从 W 的 3 号得到。后半行是**加载**提交，之前已有两条成功提交。要找加法自己的写回，再追 4 号到第 9 拍。`--window` 只筛选打印的拍号，末行始终汇总本次完整观察。

| 同一次求和 | 正常提交数 | 最后提交拍 | 观察到结束标记的拍 |
|---|---:|---:|---:|
| `python3 pipeline.py sum` | 15 | 23 | 26 |
| 再加 `--one-port` | 15 | 25 | 28 |
| 单独加 `--wait 2 1` | 15 | 32 | 35 |

默认取指口独立，W 写内存时 M 不发新访问。`--one-port` 还让数据侧优先于取指。三个时刻都从 F 首次持有入口地址的第 1 拍开始计。最后提交以前的拍数可与[提交空拍图](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/account.html)对读。这个实现是 Python 逐拍模型，前一阶段的 SystemVerilog 实现仍是多周期核。两者都没有给出芯片时钟频率。

<a id="一行里有几个不同的编号"></a>

## 怎样读逐拍记录中的拍号、动态指令编号和 PC

[`pipeline.py`](./pipeline.py) 把沿前五个位置、当拍计算和沿上事件并排打印。令 `--json` 指向一个尚不存在的文件，可以保留未被 `--window` 裁剪的记录。

| 记录字段 | 怎样读 |
|---|---|
| `cycle`、`slots`、`pcs` | 拍号从 1 开始。F、D、X、M、W 依次给出动态编号和对应 PC。空位在终端为 `-`，在 JSON 为 `null`。F 仅有候选地址，还没有读指令字 |
| `sources`、`target` | 沿前 X 的实际输入及来源。`M2` 表示 M 的 2 号指令。`want` 是提议改取的地址，能否执行还看控制 |
| `action`、`hold`、`kill` | 最终选择的推进方式。后两列在 JSON 里列出原位保持与被取消的编号。保持同一编号仍允许更新事务进度 |
| `pins` | M 的数据事务。`tx0:W@2000 110` 表示事务 0 写地址 `2000`，请求有效、获准、还没有回应。这里的 W 表示写方向。回应成功的存储到下一拍 W 级才写内存 |
| `event` | W 独有。`#0` 表示第一条正常提交。故障与结束记录也带此前的提交数，均不增加这个数。数据访问记录随正常提交交付 |

终端把 PC、地址和数据写成十六进制，编号、拍号和寄存器下标用十进制。JSON 数字是十进制。输入来源中， `RF` 表示沿前的寄存器堆，`zero` 表示常数零。

## 用短程序隔离一个控制决定

| 程序与命令 | 先追谁 |
|---|---|
| [两次写 t0](./images/writers.s)　`python3 pipeline.py writers` | 第 5 拍的 X 面前有两次定义。看两个读口都选了谁，再找加载的后继 |
| [同址先写后读](./images/reload.s)　`python3 pipeline.py reload` | 第 5 拍 M 已有地址却没有请求。查 W 的存储和下一拍的读回值 |
| [等待中的分支](./images/clash.s)　`python3 pipeline.py clash --wait 1 2` | 第 5 至 8 拍的 t0 一直是 7，它的来源变了。比较 `want` 与 `redirect` 首次出现在哪拍 |

`--wait G R` 表示先等 G 拍才接受，接受后等 R 拍才回应，两者可以为零。多次给出时按事务从 0 起循环选取等待对。例如 `--wait 1 0 --wait 0 2` 让第一次读多等 1 拍，第二次读多等 2 拍，第三次访问再用第一对。改变等待不会移动程序里的数据地址。

```sh
python3 pipeline.py clash --wait 1 2 --fail 0 0x2000 --window 5 9
```

只改变事务 0 在地址 `2000` 的回应。第 8 拍端口返回失败，3 号分支和两条年轻存储同时被取消。第 9 拍 W 报告 `1004 response`。在这一条命令后，终端退出码为 1，表示模拟的程序出错。正常结束为 0。`--limit` 用完观察拍数返回 2，参数错误也返回 2，二者有不同提示。与参考或内部约束不符则返回 3，并指出首次检出的拍号和各级身份。

<a id="同一笔读失败-两次现场"></a>

## 提前加载后，同一次读失败保留了哪些提交

[原顺序](./images/pair.s)和[提前加载](./images/early.s)各有 6 条指令。先运行前两行比较正常执行。末两行分别单独运行，预期都以故障结束。

```sh
python3 pipeline.py pair
python3 pipeline.py early
python3 pipeline.py pair --fail 1 0x2004
python3 pipeline.py early --fail 1 0x2004
```

正常执行都向 `2008` 写入 11，最后提交拍分别是 12 和 10。失败时原顺序在第 7 拍写 x12，下一拍报告 `1008`。提前版第 5 拍取消的 3 号就是那条加法，下一拍报告 `1004`。在提前版第 5 拍，W 正要交付第一次加载，M 已经用编号 1 访问了第二个字。端口按回应计数，领先于按提交计数的访问历史。[这一拍的计数关系](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/proof.html)能解释为何恰好是第二笔失败。用这两条记录辨认[哪一个前缀得到保留](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/motion.html)。

## 修改机器时保留怎样的对照

[`cores/pipeline.py`](./cores/pipeline.py) 的 `Pipeline.tick` 读取旧的五个位置，计算 X 的输入、M 的事务和五个新位置，再由原 W 更新状态。`sources`、`operand`、`interlock` 分别回答用了哪些源、从哪里拿值、能否让 D 前进。重复运行一条指令时，先查保持的项有没有同时又被下一级接走。

[`cores/pipe_check.py`](./cores/pipe_check.py) 让参考机按 W 事件前进，每拍都比较 PC、寄存器、数据内存和计数。它还从参考状态试算 M 应有的访问，检查事务归属、数据、接受与回应。它只适用于当前的一笔在途事务、M 完成后紧接 W 等约定。新设计若改变了这些约定，需要重审相应观察点，同时保留独立的顺序语义和出错对照。

```sh
python3 check_pipeline.py -v
python3 traces.py my-rows.json
```

[检查程序](./check_pipeline.py)中的 `BrokenCores` 临时制造五种错误，包括提前使用加载、重复请求、遗漏冲刷、选中较老的定义和没有提交却修改寄存器。这里的通过表示确实在预定的拍上发现了错误。固定拍号和[插图记录](./results/pipeline.json)用于复现基线。修改时序后这部分可能有意变化。请在原版上用[生成器](./traces.py)写到新文件，保留原始对照。

要加入自己的程序，沿用[整机手册](./MACHINE.md)的映像格式和链接方法，再把 JSON 路径传给 `pipeline.py`。默认装入时会拒绝子集以外的指令。专门研究错路编码时，可以加 `--probe` 让机器在运行时处理。随书程序不能替代[独立实践](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/pipeline/practice.html)中的自写程序、实现改动与证据。
