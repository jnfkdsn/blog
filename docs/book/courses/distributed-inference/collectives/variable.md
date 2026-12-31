---
description: 实跑四进程变长交换，先交换行数，再按来源确定写入偏移。
keywords: All-to-All、变长交换、前缀和、Gloo、空输入、Alltoallv、A2A
updated: 2026-12-31
pageClass: compact-tables
---

<script setup>
import CountTranspose from "./CountTranspose.vue"
</script>

# 变长 All-to-All 如何确定每个进程的接收范围

每个进程都拿到一些行。每行有一个目的秩，同一个来源的行可以分去不同地方。接收者希望把来自同一进程的行放在一起。这里没有求和，只有重排。这是变长的全互换，常写作 All-to-All-v。

一个困难出现在开辟接收缓冲区时。一个进程即使已经看完自己的所有行，也可能不知道自己将收到多少行。

## 发送计数给出一行，接收计数需要一列

在[四进程实验](../../../../../examples/distributed-inference/collectives/exchange.py)里，用 $C_{sd}$ 表示来源 $s$ 要送给目的 $d$ 的行数。每个来源先把自己的数据按目的地排成连续的段。它手里只有矩阵的第 $s$ 行。要让目的 $d$ 分配空间，就把这一行中的第 $d$ 个整数交给它。四个进程各向每个目的提供一个整数，恰好是一次等长的 All-to-All。

<CountTranspose />

以秩 2 为例。它本地一行也没有，接收计数却是 $[0,3,0,1]$。从左往右累加，在最前面补一个零，得到五个边界 $[0,0,3,3,4]$。来源 1 写到半开区间 $[0,3)$，来源 3 写到 $[3,4)$。中间连续出现两个 3，表示来源 2 不占空间。分段只要允许空区间，便不需要为零输入另外发明一种布局。

对任意目的秩 $d$，令 $o_0=0$，递推 $o_{s+1}=o_s+C_{sd}$。来源 $s$ 发往此处的第 $k$ 行，落在 $o_s+k$。相邻段首尾相接，所有非空段两两不交，末边界正是总行数。这也给出逆映射。查一行来自哪里，要找到包含它的非空区间，再减去段首。

## 相同的总长度可能掩盖对端不匹配

若秩 2 把计数写成 $[0,2,0,2]$，仍能分配四行。来源 1 实际发三行，来源 3 只发一行。检查总大小和形状都看不出这次错误。对每一对来源和目的，接收方约定的段长都得与发送方相符。

```python
dist.all_to_all_single(receive, send)
y = x.new_empty((int(receive.sum()), 3))
dist.all_to_all_single(y, x, receive.tolist(), send.tolist())
```

在 [PyTorch 2.14 的接口](https://docs.pytorch.org/docs/2.14/distributed.html#torch.distributed.all_to_all_single)中，先写输出的分段，再写输入的分段。这里分的是第 0 维，每行有三个 int64，依次为来源、目的和段内序号。秩 2 的输出形状是 $(4,3)$，最后一行是 $[3,2,0]$。秩 3 只发不收，输出形状仍要写成 $(0,3)$。两者都执行两次调用。

## 小消息里有多少是计数

四秩交换 16 个 int64 计数，扣除 4 个本地项，跨秩 96 字节。数据有 9 行，其中 2 行留在原秩，跨秩 $7\times24=168$ 字节。这里的字节数按逻辑来源到目的各计一次，不含传输协议。若每行换成 1024 个 BF16 分量，另不带标识，计数不变，跨秩数据就有 14,336 字节。

已知固定路由时可以提前分配。也可以按上限给每个对端留固定长度，付出填充成本，省去先拿到实际计数才能提交下一次交换的依赖。是否值得，既取决于空位有多少，也取决于获取计数要等多久。

在[实验包](https://jnfkdsn.github.io/blog/examples/labs/distributed-inference.zip)的 `examples/distributed-inference` 目录执行 `python3 collectives/read.py blocks` 即可核对[各进程的行标识](../../../../../examples/distributed-inference/collectives/results/blocks.json)。若还要把计算结果送回原批次，来源和段内序号只能恢复**打包后的顺序**。打包之前那次按目的地排序，仍须保存它的逆映射。
