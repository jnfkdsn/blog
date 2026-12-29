---
description: 从单卡上五段真实权重出发，追踪一个 K 头在张量并行下的源行、本地偏移、输出列和复制范围。
keywords: Qwen3ForCausalLM、QKVParallelLinear、qkv_proj、权重分片、tensor parallelism
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Weights from './Weights.vue'
</script>

# Qwen3 的权重怎样映射到融合投影与并行分片

Qwen3 的 K 头 4（从 0 编号）在权重文件里占第 512–639 行。四路张量并行时，进程 2 恰好也从本地融合矩阵的第 512 行读到它。如果照着这两个数写一个“源行号等于目标行号”的加载器，换到进程 1，算出来的键就会属于别的头。形状、头数和内存用量看上去却都正确。

[第 2 章](../entry/weights.md)解释了引擎如何找到原生模型类，以及三次投影为什么可以合在一起。这里沿相反方向追踪。给定某个进程要算的一个头，怎样才能确认它用到了正确的权重？

## 从一个注意力头找到对应的参数行和输出列

一行输入有 2048 个分量。首层的 `k_proj.weight` 有 1024 行，每个 K 头占 128 行。头 $h$ 的分量 $d$ 使用源行 $128h+d$。在单卡上，融合权重先放 16 个 Q 头，再放 8 个 K 头，最后放 8 个 V 头。于是 K 头 4 的第一个分量经过如下三处。

| 观察位置 | 在哪里找这个分量 |
|---|---|
| 磁盘上的 `k_proj.weight` | 第 $4\times128=512$ 行 |
| 模型里的 `qkv_proj.weight` | 跨过 Q 的 2048 行，取第 2560 行 |
| 计算结果 $X W_{\rm QKV}^{\mathsf T}$ | 每个词元的第 2560 列，切出 K 后是第 512 列 |

每个输出分量对应一行权重。做矩阵乘法时，这一行在转置后的权重矩阵里占一列。从结果里看到第 2560 列，便可以倒推这列应该使用哪一行权重。即使误把 K 与同宽的 V 调换，这种核对也能发现错误。

## 单卡运行时，五个投影在参数里各占哪一段

完整模型的权重索引指向两份 safetensors 文件。[独立复算](../../../../../examples/vllm/runner/layer.py)按参数原名查索引，取出词嵌入和首层参数。[这次记录](../../../../../examples/vllm/results/runner/layer.txt)中的 `checkpoint_files` 为 2，`reference_files` 却只有第一份文件。首层要核对的五个投影矩阵都在其中。

把磁盘上的 Q、K、V 权重依次与模型 `qkv_proj.weight` 中的三个行区间逐元素比较，区间分别是 $[0,2048)$、$[2048,3072)$、$[3072,4096)$。同样，门控投影和升维投影在 `gate_up_proj.weight` 中对应 $[0,6144),[6144,12288)$。五段都与原张量相等。模型按文件拆开存储，同一个进程运行完整模型时仍要装入两边的参数。

## 张量并行怎样决定全局头号与本地偏移

[参数加载器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1243-L1285)知道当前要写入 Q、K 还是 V。它先确定这个进程要算哪些头，再按本地 Q、K、V 的宽度定位写入区间。图中改变进程号时，留意原始 K 的读区间与本地 QKV 的写区间哪一个随之移动。

<Weights />

若以四路张量并行按头分片，每个进程只负责四个 Q 头和两个 KV 头。本地 QKV 的三段长度变为 512、256、256。**源偏移决定拿到哪些头，目标偏移决定前向会把它们当成哪种投影。**

仍取头 4。在进程 2 上，它现在是本地的第一个 K 头，分量 0 从源行 512 读入，紧跟在四个 Q 头之后，写到行 512。进程 1 的本地第一头却是全局 K 头 2。若也从源行 512 读入，就会重复计算头 4，漏掉头 2。

若进一步增至 16 路，每个进程只算一个 Q 头，8 个 KV 头却要供 16 个进程使用。[Qwen3Attention](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L148-L180)和 [QKV 并行层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1138-L1165)允许复制 KV 头。每两个相邻进程使用同一组 KV 参数。[参数写入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/parameter.py#L167-L191)中 Q 直接按进程号选片，K、V 用进程号整除复制倍数。这里演算的是未量化权重在这些维度上的切片，实测只使用单卡。

在这份 [Qwen3 实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L428-L477)中，内层 `Qwen3Model` 把这些投影用于各层计算，输出隐藏状态。外层 `Qwen3ForCausalLM` 还保留着独立的词表投影入口。因此接下来的首层会处理所有输入行，到[输出头](./vocab.md)才只取需要预测的行。
