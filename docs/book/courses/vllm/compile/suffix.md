---
description: 根据 KV 来源、提示计分和图模式推导后段行集，比较两个上游测试中的裁剪条件。
keywords: vLLM、DeepSeek-V4.1、后缀重放、prompt_logprobs
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import SuffixRows from './SuffixRows.vue'
</script>

# DeepSeek-V4.1 怎样为后段解码层保留必要的提示行

在 Qwen3 上，若 B 只需要最后一行预测，可以省去前面 16 行的词表投影。能否连前面几行的解码层计算也一起省掉？普通的层层独立 KV 结构中，下一层可能还需要这些位置的隐藏表示来生成 K、V。越过词表投影继续往前裁，需要额外的模型结构依据。

## 先找到最后一个提供 KV 的层

vLLM 的 [DeepSeek-V4.1 实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/models/deepseek_v41/nvidia/model.py#L1080-L1119)从 `kv_source_layer_ids` 取最大的层号。若其后还有层，模型与运行配置支持有界重放、缓存满足条件且未启用 LoRA，才有机会把计算分成两部分。

在这个分界层，[先为整批写入 KV](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/models/deepseek_v41/decoder_replay_layers.py#L75-L103)。后续所需的历史来源已经建立。对使用这份历史的后段，仍要为将被消费的位置计算查询、更新隐藏表示。满足窗口条件时，普通生成只需让必要的末尾位置继续向后计算。后段没有再要求每个更早位置都来生成独立的下一套历史。这是本模型允许裁行的关键，单凭“注意力有滑动窗口”推不出来。

这里的重放有两个含义。模型构造一个只保留指定行的批次来运行后段。CUDA Graph 重放则是把已捕获的一串设备工作重新提交。两者可以同时使用，也可以只发生其一。

## 请求计分会让一个窗口重新扩展到整段

[第一组测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/models/test_deepseek_v41_replay_batch.py#L243-L305)安排三条请求，槽号为 3、7、9，批内分别贡献 1、300、300 行。窗口为 128。若两条长提示都只做普通生成，则保留第 0 行、第一条提示的第 173–300 行、第二条的第 473–600 行，共 $1+128+128=257$ 行。原来的位置编号仍然有效，不能把最后 128 项当作从零开始的新序列。

现在让槽 7 的请求返回提示分数。即使计分只从中途开始，该版[按槽记录的保留标志](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/models/deepseek_v41/nvidia/model_state.py#L328-L339)也会让这一整个分块继续计算。后段变成 $1+300+128=429$ 行。槽 7 被下一条普通生成请求复用时，这个标志必须刷新，否则会多算 172 行。第 8 章讨论过类似的计分约束，那时限制的是能跳过多少前缀。这里 601 行都已经进入前面的层。

<SuffixRows />

## 捕获时如何预留一次可能的裁剪

[另一个批次](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/models/test_deepseek_v41_replay_batch.py#L397-L425)实际为 $1+300+100=401$ 行，描述里按 512 行准备。若允许裁剪，后段应为 $1+128+100=229$ 行。

[运行时的准备函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/models/deepseek_v41/nvidia/model_state.py#L539-L620)在 NONE 路径可以依据本次请求计算保留范围。普通 FULL 图已固定了整段执行，不能在重放到中途时请 Python 现算一次新的行集。支持此功能的 PIECEWISE 路径则可在捕获时决定，整批写完 KV 后是否留出一段单独执行的区域。

捕获时还没有将来的请求。于是两边共用[按图行数判断的条件](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/models/deepseek_v41/decoder_replay_layers.py#L84-L108)。阈值为 513 时，512 行图不会留下这个入口。降到 512 时恰好启用，运行时能据此准备 229 行的批次。拿有效行数 401 去比较，就会与已经录好的结构不一致。

[配套程序](../../../../../examples/vllm/compile/upstream.py)在单卡复跑了该版本的两组测试。[记录](../../../../../examples/vllm/results/compile/upstream.json)中的 `null` 表示没有创建裁剪批次。测试实际构造了请求状态和行选择，使用替身代替完整模型计算和部分元数据构造。它没有加载 DeepSeek 权重或测量整模加速。对新的模型，仍要先查历史由谁提供、输出需要哪些位置，再看所选图能否表达这种变化。

回到 Qwen3，同一张图今天可以服务不同的请求。[它从哪里读到刚更新的页表](./buffers.md)？
