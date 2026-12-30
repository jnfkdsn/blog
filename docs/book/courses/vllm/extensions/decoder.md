---
description: 改变第 0 层中 Q、K 归一化与旋转的次序，从配置、模型构造和残差一路追到 KV 写入与输出头。
keywords: vLLM、模型注册、Qwen3、DecoderLayer、RoPE、ForwardContext
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import RotatePair from './RotatePair.vue'
</script>

# 在 vLLM 中实现一种新的解码层

同一份权重，可以定义两个计算不同的模型。原生 Qwen3 在每个头内先对 Q、K 做 RMSNorm，再按位置旋转。现在只改第 0 层，把这两步交换。投影矩阵、归一化权重、头数和缓存形状全都保持原样。

[分组文件](./heads.md)可以在装载结束时还原成原来的模型。这次变动发生在每一次前向，而且会进入未来各步都要读的历史。我们用它实际接入一种教学变体，暂不评价未经重新训练的模型质量。

## 旋转保长度，为什么还会改变结果

对一个头的列向量 $x$，记位置 $p$ 的旋转为 $R_p$，每个分量学到的增益组成对角阵 $D$。归一化的公共分母是

$$
s(x)=\sqrt{\lVert x\rVert^2/d+\epsilon}.
$$

实数运算下，旋转保长度，$s(R_p x)=s(x)$。所以两种计算用的分母相同。区别全在分子。

$$
\begin{aligned}
y_{\rm 原}&=R_pDx/s(x),\\
y_{\rm 新}&=DR_px/s(x).
\end{aligned}
$$

挑出参与同一次平面旋转的两个坐标。把它们的增益设为 2 和 1，输入取 $(1,0)$。若转过直角，原模型先把第一维放大到 2，旋转后第二维得到 2。新模型先把 1 转到第二维，第二维的增益只有 1。两边还要除以相同的分母。

<RotatePair />

只要这对增益相等，或者这次旋转的正弦为零，这一对上的两种变换就相同。尤其在位置 0，所有旋转都退化成恒等变换。**只测一个从位置 0 开始的单词元提示，无法辨认这次改动。** 还要在实际配对的坐标上计算。这里头宽 128，前 64 个分量与后 64 个分量逐一配对。

## 从架构名到实际构造的 28 层

将[模型定义](../../../../../examples/vllm/extensions/rotated.py)所在目录放到 `PYTHONPATH` 后，按[运行程序](../../../../../examples/vllm/extensions/variant.py)注册。仍从原始模型目录读权重，显式指定新的架构名和要改的层。

```python
ModelRegistry.register_model("RotatedLM", "rotated:RotatedLM")
overrides = dict(architectures=["RotatedLM"], rotate_first_layers=[0])
llm = LLM(**options(model, skip_tokenizer_init=True, hf_overrides=overrides))
```

`RotatedLM` 是外部定义的 `nn.Module`。它建立主干、输出头和 logits 处理器。主干 `Body` 继承 [Qwen3Model](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L316-L362)，把 `decoder_layer_type` 换成自己的 `Decoder`。这样嵌入、层循环、残差的最终合并仍由主干执行。构造每一层时，`make_layers` 会把形如 `model.layers.0` 的前缀交给构造器。我们从末段取出层号，只有指定层选 `RotateFirst`，其余层选原生注意力。

前缀还决定了权重和执行状态在哪里汇合。`model.layers.0.self_attn` 下创建原有的融合投影、每头的归一化、旋转和输出投影。[同名子模块与主干的名称映射](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L417-L425)让 `AutoWeightsLoader` 仍能装入分开保存的 Q、K、V。若把属性改名，又没有提供名称映射，即使公式完全正确，装载时也可能找不到参数。

## 解码层要把什么交给下一层

先按普通残差写一层。输入 $x$，注意力贡献为 $a$，中间残差 $u=x+a$，前馈贡献为 $f=\mathrm{MLP}(\mathrm{Norm}(u))$。完整的层输出为 $u+f$。

[主干的层循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L375-L420)允许把这最后一次加法留到下一次归一化。于是我们的层接口返回两项，次序是 `(f, u)`。第一层没有传入残差，先保留原始嵌入。以后每一层进入 `input_layernorm` 时，把上一层的两项相加，同时保留和供这层的跳接使用。最后一层之后还有一次合并。

```python
if residual is None:
    residual = hidden_states
    x = self.input_layernorm(hidden_states)
else:
    x, residual = self.input_layernorm(hidden_states, residual)
update = self.self_attn(positions, x)
x, residual = self.post_attention_layernorm(update, residual)
return self.mlp(x), residual
```

若返回 `(f + u, u)`，两个形状仍对得上，下一层却读到 $f+2u$。前文[逐层对照](./compare.md)把两项相加再作比较，依据就在这里。

## 改变的是送进注意力的 Q 和 K

`RotateFirst` 复用 [Qwen3Attention 的构造器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L129-L211)。在这张卡上每行投影有 4096 个分量，拆成 2048、1024、1024。每头做归一化时要把最后一维恢复成“头数 × 128”，否则不同头会共享一个分母。

```python
q, k = self.rotary_emb(positions, q, k)
q = by_head(q, self.q_norm)
k = by_head(k, self.k_norm)
heads = self.attn(q, k, v)
return self.o_proj(heads)[0]
```

这里的 `self.attn` 是引擎的 Attention 层。它没有从这三个参数拿到页表。[执行上下文](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/forward_context.py#L137-L149)还保存着这轮的注意力元数据和写入位置。运行到[读取上下文的代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L808-L861)，层名 `model.layers.0.self_attn.attn` 将当前调用和本层缓存联系起来。新顺序生成的 K 在写入前就已经改变。新旧程序的页长和地址即使一样，跨版本沿用旧 K 也会把两套计算混到同一行注意力里。

最后，`forward` 交出隐藏状态。执行器选好需要预测的行，再调用 `compute_logits`，由 `LogitsProcessor` 与当前 `lm_head` 求词表分数。这样变体也能沿用原有采样路径。本例限定 vLLM 0.36.0、单卡、未量化、同步即时执行。要扩展到并行或图模式，还需重新验证分片、跨级残差与图中实际调用。

模型现在能生成了。下一步用[完全重算的前缀](./variant.md)检查，看看新顺序是否真的生效，缓存能否把它延续到下一轮。
