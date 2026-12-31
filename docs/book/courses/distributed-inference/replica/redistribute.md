---
description: 让两份部分和分别交给整行与分片消费者，比较三种集合通信的语义和 DTensor 的表示。
keywords: 分布式张量、DTensor、AllGather、AllReduce、ReduceScatter、重分布、归约散射
updated: 2026-12-31
pageClass: compact-tables
---

# 从下一步计算推导 AllGather、AllReduce 和 ReduceScatter

上节的两份部分和 $(-2,3)$、$(-3,9)$ 已经足以定义向量 $y=(-5,12)$。但每个进程能不能直接开始下一步？取决于它需要读到什么。

## 同一对部分和可以有两种去向

设下一步是 $u=y_0+y_1$ 和 $v=y_0-y_1$，两人各负责一个。若沿用“各自读完整的 $y$，独立计算所负责的输出”这份程序，就要把对应分量相加，再把和放到两边。这个从部分和到完整副本的操作叫 **AllReduce**，这里的归约运算是加法。

换成对每个分量平方，秩 0 只需要 $y_0$，秩 1 只需要 $y_1$。把第一个分量的和交给秩 0，第二个分量的和交给秩 1，就能分别得到 25 和 144。**ReduceScatter** 同时指定了如何合并，以及把合并后的哪一片留在哪里。若随后的程序又需要完整的平方向量，再按下标收集两片，这就是 **AllGather**。

| 操作 | 各侧送入什么 | 秩 0 得到 | 秩 1 得到 |
| --- | --- | --- | --- |
| 求和 AllReduce | 两份原始贡献 | $(-5,12)$ | $(-5,12)$ |
| 求和 ReduceScatter | 两份原始贡献 | $(-5)$ | $(12)$ |
| AllGather | 上一行的两份输出 | $(-5,12)$ | $(-5,12)$ |

最后一行在平方前收集，以便和第一行直接对照。若对原始贡献做 AllGather 也能保留全部信息，不过得到的是四个数，必须另做一次加法。通信库不会从两个长度相同的数组猜出数学意图。

## 什么时候可以把通信往后移

回到 $u,v$。由于 $f(y)=(y_0+y_1,y_0-y_1)$ 是线性函数，也可以让两侧先算 $f(p_r)$。得到 $(1,-5)$ 与 $(6,-12)$，再相加就是 $(7,-17)$。现在才按输出分片，也能得到相同的 $u,v$。这要求两侧各自有条件计算完整的 $f$，而原来的程序可能每人只保留一个输出所需的权重。把通信往后移有时会增加计算或存储。

若 $f$ 是逐项平方，就不能让每边先平方再归约。以第一个分量为例，$(-2)^2+(-3)^2=13$，少了交叉项 $2(-2)(-3)=12$。只要先把**同一坐标**的加数凑齐，就可以立刻平方，其他坐标可以留给别人。

## 用 DTensor 声明部分和与目标布局 {#在-dtensor-中声明这份约定}

[双进程程序](../../../../../examples/distributed-inference/layouts.py)用 PyTorch 的一维设备网格表示这两个进程。`y` 在每个进程里存的是局部贡献。下面两种调用从同一个 `part` 出发。

```python
mesh = DeviceMesh("cpu", [0, 1])
part = DTensor.from_local(y, mesh, [Partial()], run_check=False)
both = part.redistribute(placements=[Replicate()]).to_local()
piece = part.redistribute(placements=[Shard(0)]).to_local()
```

`Partial()` 默认按和归约。`Shard(0)` 的 0 是结果向量的第 0 维，与秩编号无关。`from_local` 在这里接受程序员对现有数据的解释。若把两份不同的贡献标成 `Replicate()` 并关闭检查，元数据不会替我们补出缺失的加数。

运行 `python layouts.py`，在[实测结果](../../../../../examples/distributed-inference/results/layout.json)中对照 `partial`、`complete` 和 `shard`。还可以顺着[放置类型的实现](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/distributed/tensor/placement_types.py#L1765)读 `Partial` 向副本和分片转换时分别调用的逻辑。这里验证的是输入输出关系。一次调用在底层经过几轮传输、哪一段链路最繁忙，还需要知道具体通信算法。
