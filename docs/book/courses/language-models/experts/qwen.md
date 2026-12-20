---
updated: 2026-12-20
description: 由 40 层文本配置追踪真实前缀的 Gated DeltaNet、路由专家与共享分支，解释为什么名单相同，写回结果仍不同。
keywords: Qwen3.6-35B-A3B、Gated DeltaNet、MoE、共享专家、路由、权重切片
pageClass: compact-tables
---

<script setup>
import LayerStrip from './LayerStrip.vue'
</script>

# Qwen3.6 的混合注意力、专家选择与共享门

一份混合模型的配置里，可以同时出现“每四层一次全注意力”和“每个位置选择八位专家”。这两条信息决定的是两件不同的事。第一条告诉我们**怎样读取前文**，第二条才告诉我们**读完后调用哪些前馈参数**。

本章从两段只相差一个词的前缀出发，追到第一次专家计算结束。

`The capital of France is the city of`

`The capital of Japan is the city of`

两份模型各自的分词器都把它们切成八项。把一个国家换成另一个，末尾四项仍相同。我们关心末行 `of` 的更新在何处开始分化。实验到第一处专家残差为止，尚未执行剩余网络和词表头，不能由此推断模型最终会续写哪座城市。

## 从两份层表定位第一次专家计算

在 [Qwen3.6-35B-A3B 的固定配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json)里，先进入 `text_config`。文本主干使用 `qwen3_5_moe_text`，宽度 2048，40 层。每四层中，前三层用 Gated DeltaNet，第四层用全注意力。**四层各有自己的 MoE**。

[另一份层表](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/config.json)来自 Nemotron 3 Super。它给一次历史更新和一次专家更新各编一个层号。试着在下面两份层表里找出第一个真正读取逐位置 KV 的地方。

<LayerStrip />

层号从 0 开始。Qwen 的第 3 层先做全注意力，有 16 个查询头、2 个 KV 头，头宽 256，然后仍要选择专家。Nemotron 的第 7 层做全注意力，专家计算在第 8 层。直接比较“40 层”和“88 层”会低估两者的相似之处，两条主干各有 40 处专家更新。

现在只沿 Qwen 的第 0 层往下走。[这一版 Transformers 的 DecoderLayer](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L826-L881)先完成一次历史更新，得到残差 $h$。MoE 读到的是经第二次 RMSNorm 得到的 $x$。

## 短卷积末行相同，递推读出已经不同

Qwen 的两条输入编号分别是

`760 6511 314 9338 369 279 3177 314`

`760 6511 314 6124 369 279 3177 314`

第一层入口的每行只由自己的词嵌入决定。末行的短卷积核长度为 4，看到的是完全相同的四行。即使不运行程序，也能预测末行卷积的结果相同。这条推理不能照搬到第二层，因为那里每行已经混入上文。

卷积输出宽度 8192，拆成 16 个查询头、16 个键头和 32 个值头，各宽 128。每个查询头和键头供两路值使用。沿一头看，[带衰减的 Delta 更新](../recurrence/gated.md)先衰减状态，再按当前键修正预测，最后读出，

$$
\begin{aligned}
\bar S_t&=a_t S_{t-1},\\
r_t&=v_t-\bar S_t^\top k_t,\\
S_t&=\bar S_t+\beta_t k_t r_t^\top,\\
o_t&=S_t^\top q_t .
\end{aligned}
$$

这里把归一化和查询缩放并入 $q_t,k_t$。在末行，两个输入具有相同的更新系数和当前键值，入口矩阵仍可能不同。将两个更新相减，可以把差异的去向单独写出来，

$$
\Delta S_t=a_t(I-\beta_t k_tk_t^\top)\Delta S_{t-1}.
$$

当前这次写入只沿键方向修正旧差异。除非恰好被消掉或查询读不到，先前的不同仍能进入 $o_t$。每头输出归一化、乘 SiLU 门，再投影回 2048 维，加上原残差，形成 $h$。

[逐行复算](../../../../../examples/language-models/experts/mixers.py)中，两条末行卷积输出逐项相同。历史更新后 $\|h_F-h_J\|_2=0.02552$。第二次归一化后，路由器输入距离为 1.86937。两处向量的尺度不同，单比两个距离的大小不能判断信息增加了多少。

## 路由的八位专家与独立的共享门

路由权重形状是 $256\times2048$。[实现](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L765-L804)先对 256 项做 Softmax，选出八项，再除以这八项之和。以 France 句的专家 226 为例，全体概率为 0.100573，参与混合的系数则为 0.267652。

两句末行按排名都是 `226、96、11、80、128、247、198、171`。到 Japan 句，专家 226 的混合系数变为 0.275548。每位专家的输入 $x$ 也已经变了。

沿[权重清单](../../../../../examples/language-models/experts/q.json)看，`gate_up_proj` 的一个专家切片含 1024 行，前 512 行和后 512 行分别提供 SwiGLU 的两次输入投影。`down_proj` 把逐项乘积从 512 维写回 2048 维。这里有三种容易混淆的门。

| 权重名称 | 输出 | 作用 |
|---|---|---|
| `mlp.gate` | 256 个分数 | 选择专家并计算混合系数 |
| 专家内部的 `gate_proj` 部分 | 512 个坐标 | 调节中间通道 |
| `shared_expert_gate` | 1 个标量 | 经 Sigmoid 调节整条共享分支 |

共享专家同样是中间宽 512 的 SwiGLU。它对每个位置执行，独立于前八名的选择。令 $B$ 是这套共享网络，$u$ 是标量门的权重，则

$$
\begin{aligned}
b&=\sigma(u^\top x)B(x),\\
y&=\sum_{i\in S} w_i E_i(x),\\
h'&=h+(b+y).
\end{aligned}
$$

France 句共享门约为 0.0677，共享专家的向量长度从 0.9822 降到 0.0665。只看路由器吐出的八个系数，根本读不到这一项。

## 只计算末行专家，能验证到哪一步

历史更新必须处理整个前缀。但这一次 MoE 按行独立、没有容量裁剪，计算末行 $h'$ 不依赖其他行的专家结果。因此可以对 16 个位置都算路由，只取两句末行实际需要的专家权重。若要继续进入下一层的历史更新，前面各行的 $h'$ 就也要补齐。

| 末行观测量 | France | Japan |
|---|---:|---:|
| 历史更新后残差的长度 | 0.66158 | 0.66278 |
| 路由分支的长度 | 0.27314 | 0.26563 |
| 共享门之后的长度 | 0.06651 | 0.06785 |
| 完成专家更新后的长度 | 0.71084 | 0.70767 |

最终两行向量的距离为 0.03224。它不等于表中最后两个长度之差，方向也在变化。下一份模型里，除了向量和系数，[名单本身也会变](./nemotron.md)。

[实验说明与权重范围](../../../../../examples/language-models/experts/README.md) · [真实路由与输出记录](../../../../../examples/language-models/experts/results/q.txt) · [专家计算程序](../../../../../examples/language-models/experts/hybrid.py)
