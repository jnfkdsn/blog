---
description: 沿着四行查询计算归并区间，再从 FlashInfer 工作区实际读出任务号、行边界与偏移。
keywords: merge_indptr、分页计划、工作区、Partial Attention、LogSumExp、FlashInfer、分片归并
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import MergeRows from './MergeRows.vue'
</script>

# 相同的分片任务为什么需要不同的合并表

两个请求各有一个查询块，分别切成 2 片和 4 片。每个 KV 头拿到的六项任务如下。

| 任务位置 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 请求编号 | 0 | 0 | 1 | 1 | 1 | 1 |
| 查询块编号 | 0 | 0 | 0 | 0 | 0 | 0 |
| KV 片号 | 0 | 1 | 0 | 1 | 2 | 3 |

从 1+3 改成 3+1，这张表一项都不变。但一个任务处理的是一块查询。块里有几行，决定了它要交出几份结果。

## 一行为什么需要多个局部结果

固定一个查询头和一行，把这一行的可见键分给若干片。记第 $k$ 个键对应的注意力分数为 $s_k$，值向量为 $v_k$。非空分片 $t$ 返回局部归一化向量 $o_t$ 和对数归一化因子 $\ell_t$。

$$
Z_t=\sum_{k\in t}e^{s_k},\qquad
o_t=\frac{\sum_{k\in t}e^{s_k}v_k}{Z_t},\qquad
\ell_t=\ln Z_t.
$$

恢复整行时，分子是各片 $Z_t o_t$ 之和，分母是 $\sum_t Z_t$。为避免直接算很大的指数，可以先减去同一个 $m=\max_t\ell_t$。

$$
o=\frac{\sum_t e^{\ell_t-m}o_t}{\sum_t e^{\ell_t-m}}.
$$

被完全遮住的片对分母贡献为零，不能把它当成一份正常的局部均值。这里每行至少可见一个键。实现可以使用以 2 为底的对数，只要恢复权重时也用同一个底。[对照程序](../../../../../examples/inference-optimization/graphs/schedule.py)用 FP32 整行计算核对输出，同时把这条 FA2 路径给出的对数值乘 $\ln 2$ 再与自然对数比较。

公式还隐含一个容易忽略的要求。参与合并的各项必须来自**同一行和同一个头**。即使每个分片的数值完全正确，只要把相邻两行的项混在一起，公式算出来的就是另一个量。

## 先按行数出局部结果，再求前缀和

对一个查询头，请求 0 的每行各需要两份局部结果，请求 1 的每行需要四份。把各行的份数写下来，构造从零开始的前缀和 $M$。第 $r$ 行读区间 $[M_r,M_{r+1})$。

| 查询分配 | 每行份数 | 合并指针 `merge_indptr` | 合计 |
|---|---|---|---:|
| A，1+3 | 2、4、4、4 | `[0,2,6,10,14]` | 14 |
| B，3+1 | 2、2、2、4 | `[0,2,4,6,10]` | 10 |

例如 B 的第 1 行应读第 2、3 项。若仍按 A 的合并表读到下标 6 之前，就会把 B 的第 2 行也算进来。后面的区间甚至可能越过 B 的有效结果末端。图里可以用旧表解释 B 已经写好的结果。这个反例只在下标上推演，不向设备提交混用两张表的程序。

<MergeRows />

还需要给产生局部结果的任务一个起点。沿用[批内行号](./workload.md)，令请求 $i$ 的第一行编号为 $s_i$，那么它的局部结果区从 $M_{s_i}$ 开始。A 的请求边界是 `[0,2,14]`，B 是 `[0,6,10]`。这就是[代码](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L577-L602)里同时出现 `o_indptr` 与 `merge_indptr` 的原因。一个把整个请求放进结果区，另一个指出每行该取哪几项。这里的下标按逻辑项计数，尚未展开头和向量分量。

把两张表连在一起，可以验算写入和读取恰好对上。请求 $i$ 有 $k_i$ 片，请求内第 $j$ 行、第 $t$ 片的[归一化统计量](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/prefill.cuh#L2373-L2394)写到逻辑项 $M_{s_i}+j k_i+t$。同一请求的每行都占 $k_i$ 项，所以 $M_{s_i+j}=M_{s_i}+j k_i$。当 $t$ 从 0 走到 $k_i-1$，恰好填满合并内核为这一行读取的区间。只要写入端和读取端有一处还在沿用旧分配，这个等式就可能失效。

## 从整数工作区读出这两张表

运行 `python3 graphs/report.py 13`。它读取[实测计划](../../../../../examples/inference-optimization/results/graphs/schedule.json)，按照页数独立枚举分片宽度，逐项核对任务编号和指针。实验中出现了一件看似矛盾的事。A 与 B 的 `_plan_info` 完全相同。

看[这个版本的序列化顺序](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L650-L670)。第 7 项和第 8 项（从 0 开始编号）是两张表在整数工作区内的**字节偏移**。读 A 和 B 时，得到的始终是 128 和 96。沿着偏移读内容才显出差别。

```python
# buf 是 uint8 工作区，四行需要五个 int32 端点
start = op._plan_info[7]
merge = op._int_workspace_buffer[start:start+20].view(torch.int32)
```

在偏移 128 处，最后一个数从 14 变成 10。这次变的是另一层间接访问要读的值。若把这段地址直接当作合并规则的唯一标识，就算缓存完全命中，仍可能用错计划。

上面故意混表的推演和[开篇的实测](./workload.md)有一处重要区别。实测时连输入的请求分界也停留在 A，所有表彼此一致，完整地执行了旧任务。它能证明整套安排必须反映新语义。要把某一项误差归因到单独一张表，还需要别的证据。
