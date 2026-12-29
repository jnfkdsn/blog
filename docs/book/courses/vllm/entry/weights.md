---
description: 从 Qwen3 检查点的参数名和形状出发，核对运行时联合 QKV 投影的每一段和输入输出权重是否共享。
keywords: ModelRegistry、safetensors、AutoWeightsLoader、QKVParallelLinear、权重共享
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import WeightRows from './WeightRows.vue'
</script>

# 模型注册与权重装载，三份投影怎样进入一个参数

在 [Qwen3-1.7B 的权重索引](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/model.safetensors.index.json)里搜索第一层注意力，会找到三个参数。

```text
model.layers.0.self_attn.q_proj.weight
model.layers.0.self_attn.k_proj.weight
model.layers.0.self_attn.v_proj.weight
```

但看 [vLLM 的前向](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L213-L225)，这一层只调用一次 `self.qkv_proj(hidden_states)`，再把结果拆开。权重索引里甚至没有 `qkv_proj.weight`。一个检查点怎样装进名字不同的模型？

## 模型类提供计算结构，索引告诉装载器去哪里读

[模型配置](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json)的 `architectures` 列出 `Qwen3ForCausalLM`。在本次原生实现路径中，[模型注册表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/registry.py#L205)把这个架构名关联到 `qwen3` 模块里的类。配置中的层数、隐藏维度、头数再决定这个类要构造多大的张量。先有了参数和它的装载方法，装载器才知道读来的数据应放在哪里。

[Runner 装载模型](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L425-L448)时取得模型装载器。[基础装载过程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/model_loader/base_loader.py#L131-L196)将实例化、填入权重和装载后处理分开。`safetensors` 索引只负责把参数名映射到分片文件。文件里怎样分片，与模型运行时要把哪些矩阵放在一起，是两个独立决定。

## 沿输出维拼接为什么等价

设本批隐藏状态为 $X\in\mathbb{R}^{T\times2048}$。按线性层的权重约定，输出写作 $XW^{\mathsf{T}}$。检查点把输出通道放在权重的第一维。

本模型 16 个 Q 头，8 个 K 头和 8 个 V 头，每头 128 个分量。因此 $W_Q$ 有 2048 行，$W_K,W_V$ 各有 1024 行。三个矩阵都读取同一份 2048 维输入。把权重上下叠放，就有

$$
\begin{gathered}
W=\begin{bmatrix}W_Q\\ W_K\\ W_V\end{bmatrix},\\[5pt]
XW^{\mathsf{T}}=
\bigl[XW_Q^{\mathsf{T}}\; XW_K^{\mathsf{T}}\; XW_V^{\mathsf{T}}\bigr].
\end{gathered}
$$

权重沿行方向堆叠。转置以后，三段结果就沿着输出的列方向排列。模型中 `split([2048, 1024, 1024], dim=-1)` 正好取回它们。这里没有投影偏置。即使数学结果相同，不同形状的矩阵内核仍可能有不同的浮点舍入。

<WeightRows />

## 参数映射还要保留分片身份

[`Qwen3Model.hf_to_vllm_mapper`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L316-L327)将 `.q_proj` 映射到 `.qkv_proj` 并标记为 `q`，其余两项也各有标记。如果只改名字，三次写入将争用同一目标，无法确定各自的范围。[`QKVParallelLinear`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1177-L1205)有了标记才能求出本设备上的大小与偏移。此处张量并行度为 1，三段的起始行依次为 0、2048 和 3072。

在 `python3 read.py 2` 的[原始记录](../../../../../examples/vllm/results/entry/single/front.txt)中，`weights` 给出了装载后的形状与三次比较。采集时[读回首层联合参数](../../../../../examples/vllm/entry/probe.py)，按上面的范围切开，逐元素比较检查点里的三份 BF16 权重，全部相等。若错误地交换 K 和 V，单看形状、总字节和一次前向能否运行都很难发现。按来源比较能直接指出哪一段不对。

## 两个权重名也可能只占一份设备存储

这个检查点还列出 `model.embed_tokens.weight` 和 `lm_head.weight`。前者查输入词向量，后者把输出隐藏状态投影到词表。配置中 `tie_word_embeddings=true`，[模型构造](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L456-L474)让输出头与输入嵌入共享权重。

运行时两者的形状都是 `[151936,2048]`，首地址也相同。一份这样的 BF16 矩阵占 593.5 MiB。如果按这两个键分别给设备预算加上一份，就会重复计算。反过来，把三个投影拼成一个参数并没有减少元素总数。估算常驻显存需要看装载后的实际存储。量化、并行切分或补齐词表都可能进一步改变它。
