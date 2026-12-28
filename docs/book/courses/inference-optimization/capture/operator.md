---
description: 用分页 KV 的写入和读取区分自定义算子的真实实现、修改声明与 FakeTensor 实现。
keywords: 自定义算子、torch.library、FakeTensor、KV Cache、算子模式
updated: 2026-12-28
pageClass: compact-tables
---

# 自定义注意力算子怎样向编译器描述输入、输出与写入

分页注意力有两种结果。新位置的注意力输出马上送去投影。新位置的 K、V 留在显存里，可能几百次调用以后仍有别的查询要读。把这段计算封装成一个库调用，调用者可以不懂库在块内怎样做归约，却必须知道哪部分存储会变化。

本章把写入和注意力计算分成两个自定义算子。这样既可以看到它们之间的依赖，也可以单独检验每一份声明。这是[同一层的完整捕获入口](../../../../../examples/inference-optimization/capture/effects.py)。

```python
def attention(pool, page, slot, rows, q, loc, valid):
    table = pool.transpose(1, 2)
    put(pool, page, slot, rows)
    return read_pages(q, table, loc, valid)
```

`table` 在写入**之前**就已经创建。它还能读到刚刚写进 `pool` 的值吗？

## 两个索引怎样选定一行 KV

`pool` 的五个轴依次是物理页、K 或 V、页内位置、KV 头、头内分量。新到的 $n$ 行合在 `rows` 里，形状是 $[n,2,H_{kv},d]$。每行都要有一个确定的目的位置。

$$
P'_{p,b,s,h,j} =
\begin{cases}
R_{i,b,h,j} & (p,s)=(p_i,s_i),\\
P_{p,b,s,h,j} & \text{otherwise}.
\end{cases}
$$

其中 $R$ 表示 `rows`，$p_i,s_i$ 来自 `page[i]` 和 `slot[i]`。这里的前提是 $(p_i,s_i)$ 彼此不同且合法。若两个请求误用了同一物理槽，第一种情况甚至不能唯一确定 $i$。把这个前提交给分配页和安排写入的调用者，算子内部就可以用一条索引赋值表达更新。

```python
@torch.library.custom_op("lesson::put", mutates_args={"pool"})
def put(pool: Tensor, page: Tensor, slot: Tensor, rows: Tensor) -> None:
    pool[page, :, slot] = rows
```

例如 `page=[2,0,0,1]`，`slot=[15,14,15,0]`。两个向量按下标配对得到四个地址。第 0 行覆盖第 2 页的最后一个槽，每个槽包含所有头的 K 和 V。没有列出的槽仍有原来的值。若需要填充行，应先排除它们或设计带有效性判断的写入接口。这个版本没有把负下标当作“忽略”。

[`torch.library.custom_op`](https://docs.pytorch.org/docs/2.9/library.html) 给这段实现注册了一个有名称、有参数约定的操作。捕获时可以把整个写入保留为 `torch.ops.lesson.put.default`，内部用索引赋值还是设备扩展，对图的调用形式没有影响。相应地，单从这个节点也无法恢复刚推导的写入范围。`mutates_args` 说的是哪个参数可能被改动，范围精确到整个 `pool` 参数。

## 转置视图让读取沿用同一块存储

假定 `pool` 连续，每页有 $L$ 个位置。忽略基地址，K 或 V 的选择记为 $b$。原张量中的元素偏移为

$$
\big(((2p+b)L+s)H_{kv}+h\big)d+j.
$$

交换第 1、2 轴后，`table[p,s,b,h,j]` 的前两项步长是 $2LH_{kv}d$ 和 $H_{kv}d$，第三项步长为 $LH_{kv}d$。代入得到同一个偏移。转置只换了寻址方式，所以先建立的视图也读得到写入。若事先用 `clone()` 留下一份副本，结论就变了。

读取时，第 $r$ 个查询可以看到的历史位置 $t$ 由 `valid[r,t]` 标记，`loc[r,t]` 存一对物理坐标。`table[p,s]` 一次就取出一对 K、V。图中的 `read_pages` 接收这张视图、查询和两张索引表，返回与查询同形状的连续输出。这里显式展开坐标是为了检查每个位置，[真实分页内核](../entry/pages.md)可以直接接受紧凑的页表。

## 只知道元数据时怎样继续跟踪下一步

这个捕获入口在注意力输出处返回。结果的形状与查询 `q` 相同，都是 $[n,H_q,d]$，三条轴依次对应新位置、查询头和头内分量。若把入口扩展到整层，捕获器还要根据结果的形状、步长、设备和类型继续推演输出投影。PyTorch 用 FakeTensor 表示这类带有张量元数据、没有可供普通计算读取的真实内容的对象。对这个自定义算子，从输入元数据就足以构造结果。

```python
@read_pages.register_fake
def fake_read(q, table, loc, valid):
    torch._check(q.dim() == 3)
    torch._check(q.size(0) == loc.size(0))
    torch._check(q.size(0) == valid.size(0))
    torch._check(q.size(-1) == table.size(-1))
    torch._check(q.size(1) % table.size(-2) == 0)
    return q.new_empty(q.shape)
```

最后一条检查来自 GQA。每个 KV 头要服务同样多的查询头，头数必须整除。当尺寸含有符号时，检查也可能约束这些符号。返回值继承 `q` 的设备和元素类型，使用新的连续存储。直接返回 `q` 虽然尺寸正确，却会声称结果与输入共享存储。

这里仍然得不到两个重要事实。`loc` 里是否填了正确的页号，单看形状无从得知。每行是否至少有一个有效位置，也得读 `valid` 里的值。调用者必须另行保证这两件事。实现还假定 K、V 的头数为正，位置表和掩码对应同一批查询、同样的历史容量。

`put` 更简单。它不返回张量，写入也不改变页池的形状和布局，因此其抽象实现只有 `return None`。即便如此，这个节点仍然必须执行。接下来用一次真正会删除节点的变换，检验编译器从哪里知道这件事。
