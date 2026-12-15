---
order: 30
title: Gather、Scatter 与索引语义
---

# Gather、Scatter 与索引语义

MoE 要把原本按 token 排列的行，交给对应专家，再把专家结果送回原 token。Gather 从“我要生成的输出”出发寻找输入位置；Scatter 从“我已有的输入贡献”出发寻找输出位置。理解这两个方向，就能读懂重排、Embedding、按专家合并以及它们的反向传播。

索引可以重复、可以改变顺序，也可以只选择原张量的一部分。不同性质决定了输出怎样分工、是否需要累加，以及优化时必须保留什么。

## 1. 用一个坐标映射描述取值

### 1.1 Gather：每个输出寻找自己的输入

先将所有坐标展平成一维，设索引函数为 φ：

$$
y_i=x_{\phi(i)}.
$$

输出 i 只需要知道自己的来源 φ(i)。若两个输出读取同一个输入，它们可以并行读；输入内容不会被修改。

例如 `x=[10,20,30]`、`index=[2,0,2]`，结果是 `[30,10,30]`。这个操作既重排了元素，也复制了元素 2，并且没有使用元素 1。因此，所有 gather 都能用索引描述，但只有索引构成双射时才有普通的逆排列。

### 1.2 多维 gather 只替换指定轴的坐标

PyTorch 的 `gather(x, dim, index)` 使用 index 的每个位置来确定一个输出位置，再替换该位置在 dim 轴上的坐标。三维时，若 dim=1：

```text
out[i,j,k] = x[i,index[i,j,k],k]
```

i、k 继续来自输出坐标，只有中间坐标被 index 中的整数替换。输出形状与 index 相同，input 与 index 的维数相同；其他轴的 index 大小受 input 对应大小约束。[gather 接口](https://docs.pytorch.org/docs/stable/generated/torch.gather.html)

以矩阵为例：

```python
x = torch.tensor([[0., 1., 2., 3.],
                  [4., 5., 6., 7.],
                  [8., 9.,10.,11.]])
columns = torch.tensor([[3,0], [1,1], [0,2]])
y = torch.gather(x, dim=1, index=columns)
# [[3,0], [5,5], [8,10]]
```

输出 `(1,0)` 和 `(1,1)` 都读取 `x[1,1]`。索引里的 1 表示这一行的列号，不是展平之后的第 1 个元素。

## 2. 整行收集与逐元素索引

MoE 分发通常希望“取第几行的整个向量”。这时可以使用一维行索引：

```python
rows = torch.tensor([2,0,2])
packed = x.index_select(0, rows)
# [[ 8, 9,10,11],
#  [ 0, 1, 2, 3],
#  [ 8, 9,10,11]]
```

它的坐标关系是 `packed[p,d] = x[rows[p],d]`，同一输出行的全部 D 个分量共享一个行号。若用 `torch.gather` 表达相同工作，需要把行号扩展为 `[P,D]` 的 index 视图：

```python
same = torch.gather(x, 0, rows[:, None].expand(-1, x.shape[1]))
```

`expand` 可以用 stride=0 的视图重复呈现行号；底层 kernel 还可以让同一行的线程共享这一元数据。逐元素随机索引与整行随机索引有不同的访存机会：后一种虽然行号不规则，行内元素仍然连续。第五章会用真实 IR 验证这一区别。

## 3. Scatter：覆盖与累加需要不同的语义

### 3.1 唯一写入者

Scatter 覆盖写可以表达为 `out[index[i]] = src[i]`。当所有 index 唯一，每个目标位置只有一个写入者，线程可以独立写回。目标中没有被覆盖的位置继续保留初始值，因此初始化也属于完整定义的一部分。

如果输入是一个排列 p，`out[p[i]]=src[i]` 恰好将各元素写到不同目的位置。计算逆排列时可以这样做：

```python
p = torch.tensor([2,0,1])
inverse = torch.empty_like(p)
inverse[p] = torch.arange(3)
# inverse = [1,2,0]
# x[p][inverse] == x
```

这里的等式使用了 p 覆盖所有位置且没有重复的前提。若把 p 改为 `[2,0,2]`，位置 2 会有两个写入者，位置 1 则没有被定义。

### 3.2 多份贡献累加到一个位置

若每份 src 都是需要保留的贡献，语义应写成：

$$
out_j=out^{initial}_j+\sum_{i:index[i]=j}src_i.
$$

整行累加可用 `index_add`：

```python
out = torch.zeros_like(x)
out = out.index_add(0, rows, torch.ones_like(packed))
# [[1,1,1,1],
#  [0,0,0,0],
#  [2,2,2,2]]
```

第 2 行接到两份贡献，所以全部为 2。`scatter_add` 则为每个 src 元素单独提供目标轴坐标。两者的选择取决于索引粒度。

实现累加有几条常见路线：

| 分工 | 怎样避免丢失贡献 | 额外成本 |
|---|---|---|
| 按输入分工，原子累加 | 每次 read-modify-write 作为原子操作 | 热门地址竞争、浮点合并顺序变化 |
| 按输出分工，收集全部贡献 | 一个 program 持有最终输出并完成归约 | 需要反向索引或先构造分组 |
| 先排序或分段，再归约 | 同目标的贡献连续排列并合并 | 排序/扫描、临时存储与阶段启动 |

MoE 已经知道每个 token 有 k 条路由，可以保存逆映射，让输出 program 收集这 k 份结果。这使输出合并获得唯一写入者，后续会直接实现这一方案。

重复索引上的覆盖写无法表达上述求和；PyTorch 对重复 scatter 覆盖也不给出稳定的选择结果。[scatter 契约](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_.html) 对浮点原子加，正确累加所有贡献与逐位可重复是两项性质：不同顺序可能产生不同舍入结果。[scatter_add 契约](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.scatter_add_.html)

## 4. 为什么 gather 的反向是 scatter-add

### 4.1 同一输入收到多个上游梯度

对于 `y_i=x_{φ(i)}`，输入 `x_j` 影响所有满足 `φ(i)=j` 的输出。因此：

$$
\frac{\partial L}{\partial x_j}
=\sum_{i:\phi(i)=j}\frac{\partial L}{\partial y_i}.
$$

用第一节的二维例子，损失取 `y.sum()`，每个输出的上游梯度都是 1。`x[1,1]` 被读取两次，所以其梯度是 2；没有被读取的元素梯度为 0。实际结果为：

```text
[[1,0,0,1],
 [0,2,0,0],
 [1,0,1,0]]
```

反向传播需要的是所有使用者贡献的和。这里的重复索引直接来自正向的复用关系，与模型是否使用稀疏权重无关。

### 4.2 用选择矩阵统一这两种方向

把输入展平，定义每行只有一个 1 的矩阵 G，`G[i,φ(i)]=1`，则 gather 为 `y=Gx`。它对输入的线性伴随是 `Gᵀv`，将 v 的各分量累加回原位置。

当索引是排列时，G 是排列矩阵，`GᵀG=I`，转置也是逆。存在重复或遗漏时，`GᵀG` 的对角项记录每个输入被选择的次数，因而 gather 后 scatter-add 会累加副本。这个关系同样解释了 Embedding 的权重梯度：同一个词被多次使用，其对应行累积多份梯度。

实验还验证了伴随恒等式 `⟨Gx,v⟩=⟨x,Gᵀv⟩`。两侧实际都为 284，独立的三维逐坐标检查覆盖了三个 dim 的 52 个输出位置。

## 5. 索引怎样改变访存成本

对连续复制，地址可由起点和 lane 偏移算出。对间接读取：

```text
读 index[i] → 计算 base + index[i]*element_size → 读真正的值
```

第二次地址依赖第一次读取的结果，形成访存依赖链。对于 FP32 一维 gather，理想化逻辑流量包括一份索引、一份输入和一份输出；实际内存事务还取决于索引是否让相邻线程访问相邻地址、同一缓存 sector 是否重复利用，以及工作集是否留在缓存中。

若采用 int32 索引、FP32 数据，逐元素索引需要每个输出额外读取 4 字节索引。整行 gather 则让一个 4 字节行号服务 D 个分量，摊到每个值约为 `4/D` 字节。实现中缓存和线程分工还会改变实际读取次数，但这个模型说明了为何“保留连续的行内轴”很有价值。

Scatter-add 又加入了目的地址冲突：索引越集中，缓存局部性可能越好，竞争也可能越强。选择优化方案时，要同时观察地址分布与输出归属。

## 6. 理解与实验

参考程序[indexing.py](../../../../../examples/triton/irregular/indexing.py)可用 CPU 运行；[参考结果](../../../../../examples/triton/results/irregular/indexing.json)保存了坐标、梯度和排列核对。

1. 给定 `x=[2,5,7]`、`index=[1,1,0]`，先 gather，再把结果 scatter-add 到全零的原大小数组，得到什么？
2. 对 `X:[4,8]` 收集行 `[3,0,3]`，输出形状是什么？若每个输出元素都为损失贡献 1，原输入哪一行梯度最大？
3. 一个输出 program 已经知道 token 的两份专家结果位于 packed 行 2、7，怎样完成加权合并并让最终输出只有一个写入者？

下一章使用同样的映射关系，构造[Token 分发与结果合并](./04_dispatch_combine.md)。
