---
order: 40
title: MoE 的 Token 分发与结果合并
---

# MoE 的 Token 分发与结果合并

Router 给出每个 token 的 k 个专家，而矩阵乘希望连续读取同一专家的多行输入。分发阶段建立这两种排列之间的对应：将专家任务按专家归组，记录每行来自哪个 token、属于哪条路由；计算结束后，按记录取回贡献并合并。

整个过程最重要的对象是 **assignment，一条 token 到专家的计算任务**。一个 token 可以有 k 条 assignment，因而分组排列作用于 T*k 条任务。把这件事说清楚，复制、排列和最终归约就各有明确的位置。

## 1. 任务身份与三种坐标

设原 token 编号 t，路由槽号 s，专家编号 e。将 `(t,s)` 编码为：

$$
q=tk+s,\qquad t=\lfloor q/k\rfloor,\qquad s=q\bmod k.
$$

q 是 assignment 编号，e=`ids[t,s]`。分发后，该任务位于 packed 矩阵的第 p 行。于是有两张互逆表：

```text
permutation[p] = q     packed 行对应哪条原任务
inverse[q] = p         原任务被放到了哪行
```

它们是 T*k 个任务的双射。输入向量读取 `X[q//k,:]`，所以不同任务仍可以复制同一个 token 的行。最终恢复时，`inverse` 先恢复任务顺序，再沿 s 归约；仅做逆排列还没有完成 k 路合并。

## 2. 计数与前缀给每个专家划出区间

### 2.1 分组边界

令 `count[e]` 为专家 e 的任务数，构造长度 E+1 的前缀表：

$$
offset[0]=0,\qquad offset[e+1]=offset[e]+count[e].
$$

专家 e 独占 packed 行区间 `[offset[e],offset[e+1])`。空专家的左右边界相同；所有区间连续拼接，最后一个边界为 T*k。

沿用第二章四个 token 的路由：

```text
ids = [[2,0], [1,2], [2,1], [0,2]]
按 q 展平的专家号 = [2,0,1,2,2,1,0,2]
count  = [2,2,4,0]
offset = [0,2,4,8,8]
```

若同专家内部保持 q 的原顺序，得到：

| 专家 | packed 行 p | 原任务 q | 原 token t |
|---|---|---|---|
| 0 | 0、1 | 1、6 | 0、3 |
| 1 | 2、3 | 2、5 | 1、2 |
| 2 | 4、5、6、7 | 0、3、4、7 | 0、1、2、3 |
| 3 | 空 | 空 | 空 |

因此：

```text
permutation = [1,6,2,5,0,3,4,7]
inverse     = [4,0,2,5,6,3,1,7]
packed 的 token 顺序 = [0,3,1,2,0,1,2,3]
```

### 2.2 排序与原子预约两种构造路线

稳定排序可以直接得到 permutation：将每条任务的专家号作为 key，q 作为保留的身份。参考实现是：

```python
flat = ids.reshape(-1)
permutation = torch.argsort(flat, stable=True)
counts = torch.bincount(flat, minlength=experts)
offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
inverse = torch.empty_like(permutation)
inverse[permutation] = torch.arange(flat.numel(), device=ids.device)
```

排序让同组任务有确定顺序，代价包括键值处理、临时空间和若干读写阶段。另一条路线先计数和求前缀，再让每条任务在专家区间内预约一个位置：

```python
# permutation_kernel 中的真实关键操作
e = tl.load(IDs + q, q < A, other=0)
start = tl.load(Offsets + e)
local = tl.atomic_add(Cursor + e, 1, mask=q < A, sem='relaxed')
position = start + local
tl.store(P + position, q, q < A)
tl.store(Inverse + q, position, q < A)
```

每次原子加返回不同的旧计数，因而同专家的任务取得不同槽位。区间外的专家有不同 start，各组也不会互相覆盖。预约顺序取决于 GPU 执行，同专家内部的排列可以变化；只要 P 和 Inverse 配对记录，后续仍能恢复正确结果。

这里使用 relaxed 的原因是原子操作承担“分配唯一编号”的工作，消费者在后续同 stream 的 kernel 中运行。阶段间执行顺序保证整个排列已经写完，才开始读取。这一实现没有在同一个 kernel 内用 cursor 值宣告数据就绪。

## 3. 分发阶段的数据与工作量

配套 GPU 实现按以下顺序执行：

| 阶段 | 输入 → 输出 | 当前实现与代价 |
|---|---|---|
| 计数 | ids → count | 每个专家扫描任务，比较量 O(E*T*k) |
| 前缀 | count → offset | 一个 program 内对 E 个计数做 scan，并清零预约计数器 |
| 预约 | ids、offset → P、Inverse | 每条任务一次原子预约和两次索引写入 |
| 收集 | X、P → packed | 每条任务复制 D 个分量 |

计数选择逐专家扫描，便于观察边界，E 很大时会重复读取大量 ids。生产实现还会采用分块直方图、局部计数合并、排序或融合的前处理。它们共享“每组区间足够大、每条任务获得唯一位置”的正确性条件，成本则由专家数、任务数和偏斜程度决定。

计数到 offsets 的前缀和由 scan 完成；线程内、warp 内与跨 warp 的实现可以接到[前缀扫描](../scheduling/scan.md)，分别分析工作量和交接成本。

收集的坐标关系是：

$$
packed[p,d]=X[\lfloor P[p]/k\rfloor,d].
$$

如果每个元素为 b 字节，显式打包写出 `TkDb` 字节，同时读取相应输入。不同任务读取同一 token 时可能命中缓存。直接在 GEMM 中根据 P 间接取行，可以省掉 packed 的写入与再读取，也会把索引和不规则访问带进矩阵计算；第六、八章将比较这个选择。

## 4. 输出合并：让一个 program 持有最终结果

设专家输出已经写入 `Z:[Tk,D]`，行顺序与 packed 一致。最终计算为：

$$
Y[t,d]=\sum_{s=0}^{k-1}\alpha[t,s]\,
Z[inverse[tk+s],d].
$$

参考代码先恢复任务顺序，再作加权求和：

```python
ordered = z[inverse].reshape(t, k, z.shape[-1])
out = (ordered * weights[:, :, None]).sum(1)
```

GPU 版本直接计算每个 `(t,d)`，避免生成这个完整的三维中间张量：

```python
acc = tl.full((B,), 0, tl.float32)
for s in tl.static_range(K):
    q = t * K + s
    p = tl.load(Inverse + q, t < T, other=0)
    alpha = tl.load(Weights + q, t < T, other=0).to(tl.float32)
    value = tl.load(Z + p * D + col, n < T * D, other=0).to(tl.float32)
    acc += value * alpha
tl.store(Y + n, acc, n < T * D)
```

每个输出元素只有一个写入者，k 路累加在该线程的局部值中完成。若改为每个专家算完后直接向 Y 原子累加，就需要初始化 Y、处理跨专家竞争，并接受相应的浮点求和顺序。两种路线的取舍与 k、D、融合机会和中间输出存储有关。

## 5. 容量、填充与无丢弃执行

### 5.1 固定容量处理的是模型与系统的共同约定

一种实现为每个专家预留 C 行，例如由容量系数 c 选择 `ceil(c*Tk/E)`。当 `count[e]>C`，需要明确多出的任务怎样处理：丢弃、溢出执行或其他模型规定的路线。预留存储并不会自动定义溢出语义。

上面的路由若每个专家只保留最早两条任务，专家 2 会丢掉 q=4、7，分别是 token 2 和 3 的一条贡献。保持原合并权重时，这两个输出会少一项；若重新归一化幸存权重，又得到另一种函数。容量策略必须在模型参考实现中明确，编译器只能优化已确定的策略。

### 5.2 紧凑区间与对齐区间

本专题主线保留所有任务，紧凑地存为 Tk 行。若 GEMM 的行 tile 为 BM，另一种选择是给专家 e 分配 `ceil(count[e]/BM)*BM` 行。新增行放零并保留有效性 mask。

对齐可以简化每组起点和块表，代价是存储与无效计算。E=4、计数 `[2,2,4,0]`、BM=4 时，有效任务 8 行，对齐存储为 12 行。填充率还会随着 batch 和路由偏斜改变，不能只用一个全局“稀疏率”预测成本。

## 6. 用不变量检查实现

在开始比较速度之前，先检查以下关系：

1. `offset[0]=0`、`offset[E]=Tk`，相邻差等于 count。
2. P 恰好包含 0 到 Tk−1；`P[Inverse[q]]=q`。
3. 专家 e 区间内的每个 q 都满足 `ids.flatten()[q]=e`。
4. pack 使用 `q//k` 读取输入；combine 使用 q 找权重、使用 Inverse[q] 找专家结果。

这些条件允许同专家内部变化顺序，也覆盖空专家和空 batch。CPU [routing.py](../../../../../examples/triton/irregular/routing.py)检查了 24 组 T/E/k 组合；[GPU 对照](../../../../../examples/triton/irregular/observe_dispatch.py)检查了十组输入，包括 T=0、k=3、D=37、均匀与集中路由。pack 和整数索引关系完全匹配，FP32 合并最大误差为 `2.38e-7`。

[CPU 参考结果](../../../../../examples/triton/results/irregular/routing.json) · [GPU 参考结果](../../../../../examples/triton/results/irregular/dispatch_gpu.json) · [GPU 实现](../../../../../examples/triton/irregular/dispatch_kernels.py)

## 7. 理解与局部任务

1. 将专家 0 区间里的两行互换，需要同时修改哪张映射表，才能保持最后输出？
2. `count=[0,3,1]`、k=2 时能否推断原 token 顺序？还需要保存什么信息？
3. 按第八章的练习入口实现输出拥有者形式的合并。改变 k 后，检查每个 token 的全部贡献都恰好使用一次。

下一章沿间接索引进入[不规则访存的编译](./05_indirect_lowering.md)，观察哪些地址性质仍然能够被证明并用于向量化。
