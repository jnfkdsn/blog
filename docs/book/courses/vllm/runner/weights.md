---
description: 沿模型注册、权重映射和分片装载追踪一个 K 头，核对单卡上五段真实权重，再推导多卡时的切片与复制。
keywords: Qwen3ForCausalLM、WeightsMapper、QKVParallelLinear、AutoWeightsLoader、tensor parallelism
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Weights from './Weights.vue'
</script>

# 从 Qwen3 的配置与权重文件到融合投影

执行器准备好词元和位置之后，调用的模型并不需要知道请求的外部名字。它需要的是一组能按正确数学含义解释这些输入的参数。打开 Qwen3 的权重索引，能找到 `model.layers.0.self_attn.k_proj.weight`。在实际运行的模块里找同名参数却会落空。要确认这一头的键是怎样算出的，得把磁盘上的名字、内存中的切片和计算中的头号联系起来。

## 从 architectures 到原生模型类

[这份配置](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json)的 `architectures` 包含 `Qwen3ForCausalLM`。[模型加载器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/model_loader/utils.py#L379-L398)把候选名交给注册表。[原生实现条目](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/registry.py#L200-L209)指向 `qwen3.py`。运行记录里同样可以查到最终对象的类型。若一个模型由 Transformers 后端承接，单凭配置名就沿原生实现往下读会走错分支。

这次的 [Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L428-L477) 包着 `Qwen3Model`，外面还有输出头和 logits 处理器。内层负责把输入变为隐藏状态。输出头留在外层，执行器就能等到决定取哪些行后才投影。这正是[上一章的选行](./take.md)能节省计算的地方。

## 三组输出维度怎样装进一个参数

采用权重形状 $[\text{输出宽度},\text{输入宽度}]$。隐藏宽 2048，16 个查询头、8 个键值头，每头 128 维。给一个 $N\times2048$ 的输入 $X$，令 $Q=XW_Q^\mathsf T$，K 和 V 同理。三次各自独立的线性变换可以写成

$$
X\begin{bmatrix}
W_Q\\W_K\\W_V
\end{bmatrix}^{\!\mathsf T}
=\begin{bmatrix}Q & K & V\end{bmatrix}.
$$

在权重上沿行堆叠，在结果上按列切开。三段输出宽度依次为 2048、1024、1024。若把 4096 列平均分成三段，第一步就无法得到正确头数。即便只把等宽的 K 与 V 调换，矩阵形状也不会报警。

[WeightsMapper](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L316-L328)把三个后缀都改写为 `qkv_proj`，同时保留 `q`、`k`、`v` 三个分片标识。另两组 `gate_proj` 与 `up_proj` 进入同一个参数，靠标识 0 和 1 区分。[装载分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1243-L1285)依标识计算目标偏移和宽度。所以读一个融合参数时，完整信息是目标参数名加上写入区间。

<Weights />

## 文件分片和张量并行切片怎样区分

完整模型的权重索引指向两份 safetensors 文件。[独立复算](../../../../../examples/vllm/runner/layer.py)按参数原名查索引，取出词嵌入和首层参数。[这次记录](../../../../../examples/vllm/results/runner/layer.txt)中的 `checkpoint_files` 为 2，`reference_files` 却只有第一份文件。首层要核对的五个投影矩阵都在其中。

在执行器的 `qkv_proj.weight` 中逐元素核对区间 $[0,2048)$、$[2048,3072)$、$[3072,4096)$。在 `gate_up_proj.weight` 中核对 $[0,6144),[6144,12288)$。五段都与原张量相等。模型按文件拆开存储，同一个进程运行完整模型时仍要装入两边的参数。

若以四路张量并行按头分片，每个进程只负责四个 Q 头和两个 KV 头。本地 QKV 的三段长度变为 512、256、256。以从 0 开始的进程 2 为例，全局 K 头 4、5 在原始 K 矩阵占行 512–767，写入本地融合权重的行 512–767。两边的数字恰巧一样。换进程 1，源行变为 256–511，目标仍从 512 起。**源偏移决定拿到哪些头，目标偏移决定前向会把它们当成哪种投影。**

若进一步增至 16 路，8 个 KV 头不够一人一个。[Qwen3Attention](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L148-L180)和 [QKV 并行层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/linear.py#L1138-L1165)允许复制 KV 头。每两个相邻进程使用同一组 KV 参数。[参数写入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/parameter.py#L167-L191)中 Q 直接按进程号选片，K、V 用进程号整除复制倍数。这里演算的是未量化权重在这些维度上的切片，实测只使用单卡。
