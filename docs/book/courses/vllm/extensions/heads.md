---
description: 沿一个查询头追踪文件偏移、投影名称、分片标记和目标矩阵中的实际行号。
keywords: vLLM、GQA、分片、WeightsMapper、融合投影
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import HeadRows from './HeadRows.vue'
</script>

# 分组权重怎样还原成融合 QKV 投影

一行输入有 1024 个分量。每个注意力头要产生 128 个分量，所以文件中的一个头占据 $128\times1024$ 个权重。按 PyTorch 的约定，输入 $x$ 乘的是 $W^\top$，选择某个输出头就要选取 $W$ 的一段**行**。

Qwen3-0.6B 有 16 个查询头、8 个键头和 8 个值头。第 $g$ 个键头服务于查询头 $2g$ 和 $2g+1$。实验文件中，第 $g$ 组直接按这个关系排列。

```text
组 0   Q0    Q1    K0    V0
组 1   Q2    Q3    K1    V1
 ...
组 7   Q14   Q15   K7    V7
```

## 文件里相邻，输出里可能相距很远

以 K1 的第一个分量为例。文件中的头从 0 编号，K1 的编号为 6，起始行下标为 $6\times128=768$。原生注意力拿到融合投影的输出后，会先切走 2048 个查询分量，接着切走 1024 个键分量。因此 K1 必须从融合矩阵的行下标 $2048+128=2176$开始。若把文件简单展平为 `[4096, 1024]`，这一行装的会是 Q9。

<HeadRows />

把头号换成任意 $g$，四个头在文件中的序号为 $4g$ 到 $4g+3$，在目标中的序号依次是 $2g,2g+1,16+g,24+g$。两种顺序各有自己的用途。前者将共享一个键头的参数放在一起，后者允许[一次投影后按连续区间切分输出](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L213)。

## 恢复逻辑权重，把物理装载留给层

[恢复函数](../../../../../examples/vllm/extensions/grouped.py)先断言输入形状是 `[8, 4, 128, 1024]`。下面只看一层的核心操作，`stem` 是以 `self_attn.` 结尾的完整名称前缀。

```python
q, k, v = w.split([2, 1, 1], dim=1)
for name, t in zip("qkv", (q, k, v)):
    yield stem + name + "_proj.weight", t.reshape(-1, 1024)
```

切出 Q 时，两个组之间仍隔着 K 和 V。`split` 可以只给一个视图，后面的 `reshape` 要把隔开的行接起来，本例会产生新存储。得到的三张矩阵分别有 2048、1024、1024 行。

[名称映射](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L316)把三条名字都改到 `qkv_proj`，同时保留 `q`、`k`、`v` 标记。[参数装载器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/utils.py#L149)传下这个标记，[融合层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1243)才知道一份 1024 行的权重应写到中间还是末尾。只改名字会丢掉恰好能区分 K 和 V 的信息。

这里碰到了三个不同的“分片”。索引文件决定从哪个文件读字节。投影标记决定它属于融合参数的哪一段。张量并行还会决定本进程拥有这一段的哪些头。本例两个文件按层分开，一张卡依然读齐全部 28 层。把文件数从一改成二，执行端并没有因此只分到一半的头。
