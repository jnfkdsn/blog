---
description: 以真实工作进程交换块，检查临时缓冲、消息标签、填充和全模型的后继选择。
keywords: Gloo、非阻塞通信、缓冲复用、填充、Qwen3
updated: 2026-12-31
pageClass: compact-tables
---

# 用手写环替换 Qwen 的 57 次求和

只要让[上一节的每条边](./ring.md)真的传输数组，就能用点对点通信替换[前向里的求和](../replica/load.md)。但把箭头翻译成代码时，顺序稍有不同，四个进程可能一个也走不完第一轮。

## 接收、发送和等待放在哪里

设每个秩都先阻塞发送，发送必须等到对方提交接收才能完成。每人都在等后继，没有人走到接收。即便某个后端在小消息时可以先把数据复制到内部缓冲，这段程序也把能否前进交给了缓冲容量。

[`ring_sum`](../../../../../examples/distributed-inference/collectives/ring.py)在每轮保留一个单独的接收块 `incoming`。每个进程先提交接收，再提交发送，最后才等待完成。

```python
rx = dist.irecv(incoming, prev, tag=tag)
tx = dist.isend(blocks[src], nxt, tag=tag)
rx.wait()
tx.wait()
```

这样做有两个理由。接收完成后，本进程才能把新来的数加到自己的值上。发送完成前，提交给后端的缓冲内容也不能被改写。这份 CPU 实现等两者都完成才更新目标块，下一轮才能复用 `incoming`。轮号作为 Gloo 消息标签使用。同一进程不同时执行两次环，最后一轮也已等完，下一次归约可以重新从 0 编号。不能把这套标签匹配照搬到不支持标签的后端。

## 用三个长度检查每一次交接

在[第一专题的 CPU 环境](../../../../../examples/distributed-inference/README.md)里，进入 `examples/distributed-inference`。

```bash
python collectives/experiment.py blocks --out runs/blocks
python collectives/read.py blocks --file runs/blocks/blocks.json
```

四个独立进程采用同一组输入分别运行手写环和 `dist.all_reduce`。后者在这里提供数值参照。回读程序还会检查每一跳的块号与前驱的发送值，对有效坐标另核对来源。全为零的填充块没有可供区分来源的数值标记。两段代码恰好给出相同的最终值，不能替代这项检查。

若每秩有 $n$ 个 int64，块宽取 $w=\lceil n/4\rceil$，在向量末端补零，归约后只取前 $n$ 项。对按坐标独立求和，额外坐标不会参与原有坐标的计算。每轮发 $8w$ 字节，六轮合计如下。

| 有效元素 | 补齐后 | 每秩六轮发送 |
| ---: | ---: | ---: |
| 8 | 8 | 96 B |
| 10 | 12 | 144 B |
| 1 | 4 | 48 B |

只有一个数时，四块中三块没有有效元素，仍然占用传输和等待。[这组记录](../../../../../examples/distributed-inference/collectives/results/blocks.json)显示的是固定宽度实现的代价。也可以按实际长度发送不等块，需要重新匹配每条边的收发范围。

## 从一次求和走到下一次预测

把 `--reduction ring` 交给[原启动器](../../../../../examples/distributed-inference/run.py)。小模型无需下载权重。运行完整模型时，`MODEL` 指向第一专题使用的本地 Qwen3-0.6B 目录。

```bash
python run.py --reduction ring --out runs/tiny-ring
python run.py --reduction ring --model "$MODEL" --out runs/full-ring
python read.py runs/full-ring/result.json --layer 27
```

两秩的环很短。设两个矩阵各分为上下半块。第 1 轮秩 0 发下半、收上半，秩 1 发上半、收下半。各加上本地贡献，第 2 轮互换已经求好的两半。矩阵按连续元素展平再平分，即使只有一行也可以分开。

从[完整模型记录](../../../../../examples/distributed-inference/collectives/results/ring-qwen.json)中只抽取秩 0 自主生成的求和过程。没有本地模型也可运行 `python3 collectives/read.py ring-qwen`。

每次前向都有 57 次求和，每次求和分两轮，秩 0 合计发出 114 块。块数保持不变，块里放多少行取决于本次前向新算了几个位置。

| 已算位置数 | 块载荷合计 | 选出编号 |
| ---: | ---: | ---: |
| 27 | 6,303,744 B | 576 |
| 28 | 233,472 B | 3538 |
| 29 | 233,472 B | 702 |
| 30 | 233,472 B | 264 |

此时可以解释第 6 章的巧合了。**恰好两秩、没有填充、只计一个秩单向发出的块**，两轮各发半个矩阵，恰好等于交给求和的输入长度。换成四秩就不等了。这里没有把候选交换、建组和传输协议算进去，也没有记录网卡的字节计数。

再运行一次，增加 `--last-only`，输出改用 `runs/last-ring`。运行 `python collectives/last.py runs/full-ring runs/last-ring`，直接比较两轮采集的原始张量。第 6 章[推导的末层裁剪](./contract.md)在这里把每秩首轮发送量降到 6,090,752 字节，发出的块数仍是 114。后面三轮本来就只有一个新位置，没有可省的行。

未裁剪的四个选择与[原程序](../../../../../examples/distributed-inference/results/qwen.json)相同。按独算前缀另跑的四轮，完整词表最大绝对误差均小于 $2.4\times10^{-5}$。手写环走的是本机 CPU 回环。这个实验检验了归约和后继消费，原生后端究竟用哪种算法、换到 GPU 后能否更快，仍需要另外的证据。[第 9 章](./latency.md)会用这份发送记录估计从预填充到单行解码能省多少等待。
