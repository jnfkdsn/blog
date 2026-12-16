---
updated: 2026-12-16
description: 只拿一份配置，沿 Transformers 找到网络类，算出每层的投影、偏置和全模型参数量。再用一行掩码辨认窗口开关的实际作用。
keywords: Qwen2.5、Qwen2Config、AutoModelForCausalLM、参数量、滑动窗口、权重绑定、rope_theta、rms_norm_eps、hidden_act
pageClass: compact-tables
---

# 从配置还原 Qwen2.5-0.5B

拿到一份新模型时，最小的文件有时最值得先读。这里的 [config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json) 只有 681 字节。还没读到任何一个训练出来的数，我们就能预测这个模型需要一张 151,936 行的词表、每层恰好三条投影偏置，以及总共 494,032,768 个独立参数。

其中有些答案能从文件直接读出，有些必须去看代码。最后还有一个地方，文件和运行时警告看起来在说相反的话。

## 为什么 Qwen2.5 会进入 Qwen2 的代码

这次用的是 [Qwen2.5-0.5B 基座模型](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，直接给它一段文字去续写。后面从配置、权重到分词器都取自这一个版本。执行路径固定在 Transformers 4.49.0 的 PyTorch 实现，注意力选 `eager`，便于看清每一步。

打开文件先看两个字段。

```text
model_type     qwen2
architectures  Qwen2ForCausalLM
```

`AutoConfig` 先用 `model_type` 找到对应的配置类，得到一份 `Qwen2Config`。同一套解码器上可以接不同任务，因此还要知道调用者想用它做什么。`AutoModelForCausalLM` 查的是[因果语言模型映射](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/modeling_auto.py#L564)，这里找到 `Qwen2ForCausalLM`。若换成基础模型入口，找到的会是[给出隐藏表示的 Qwen2Model](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/modeling_auto.py#L227)。

`architectures` 提供保存时的类名线索。当映射中有多个候选时，[选择函数](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/auto_factory.py#L387-L405)可以拿它来匹配。在这里对应项只有一个。沿着 `qwen2` 才能找到应读的源码。文件里另有 `transformers_version`，记录的是 4.40.1。加载时执行的具体实现取决于当前安装的库。

## 沿一行输入还原 24 层网络

假设一次送入四个编号。下表省略批次维，先在头拆开之前看每一行有多宽。

| 位置 | 行数 | 每行宽度 |
|---|---:|---:|
| 嵌入与残差流 | 4 | 896 |
| 查询投影 | 4 | 896 |
| 键投影、值投影各自 | 4 | 128 |
| 多头拼接 | 4 | 896 |
| 前馈的两路升维各自 | 4 | 4,864 |
| 每层输出 | 4 | 896 |
| 全行词表分数 | 4 | 151,936 |

先用 `hidden_size` 和 `num_attention_heads` 相除，$896/14=64$。[注意力构造函数](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L133-L172)允许配置另给头宽。这份文件没有覆盖它，除法才是这里的计算方法。

`num_key_value_heads` 为 2。每行给 14 个查询头各写 64 个数，键和值只各写 $2\times64=128$ 个数。源码中的 `num_key_value_groups` 恰好是 7。结合[上一章的编号](./groups.md)就能读出，这个变量装的是每个 KV 头服务的查询头数。用它去决定要分配几份缓存，就把 2 和 7 搞反了。

再沿[解码层的前向](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L255-L281)往下走。第一次 RMSNorm 后产生 Q、K、V，旋转查询与键，按组读取，再投影回 896 维加入原输入。第二次 RMSNorm 后，门和上投影各产生 4,864 个数。门经过 SiLU，再与另一路逐元素相乘，最后降回 896 维并加回残差。两条宽分支做的是相乘，降维矩阵的输入宽度仍为 4,864。

这样的层重复 24 次，配置相同，参数各自独立。主干末尾还有一次 RMSNorm。把某一行的 896 个数对照整张词表，才得到这行的 151,936 个候选分数。若只要最后一行预测，可把选行放到词表投影之前。[第 18 章](./continuation.md)会看到实际生成正是这样做的。

## 逐项算出 0.5B 的来历

沿用 PyTorch 线性层的存法，每行权重对应一个输出通道。对照构造函数，Q、K、V 有偏置，输出投影没有。这一点无法仅凭头数推出。

| 单层项目 | 参数数 |
|---|---:|
| Q 和输出的两张方阵 | 1,605,632 |
| K 和 V 的两张窄矩阵 | 229,376 |
| Q、K、V 偏置 | 1,152 |
| 前馈的三张矩阵 | 13,074,432 |
| 两次 RMSNorm 的增益 | 1,792 |
| 每层合计 | 14,912,384 |

最大的部分来自前馈，$3\times896\times4864$。每层有两次归一化，各有一个长度为 896 的增益向量。旋转角度由位置、头宽和频率规则确定，这里没有可学习的位置表。

24 层合计 357,897,216。再加上最后一次归一化的 896，得到 357,898,112。还缺词表。

```text
151936 × 896 = 136134656
```

输入和输出确实都要读这张表。`tie_word_embeddings` 为真，表示应当[绑定输入与输出权重](../text/tying.md)。若实现遵守这份约定，参数只加一次，总计 **494,032,768**，用十亿作单位约为 0.494B。重复计算一次词表会虚增超过一亿个参数。

[配置实验](../../../../../examples/language-models/checkpoint/blueprint.py)用 PyTorch 的 `meta` 设备创建结构。张量有形状，不需要为这些参数分配实际数值。逐个统计参数、检查输入和输出是否指向同一对象，就能把手算和库构造出的网络对上。[输出记录](../../../../../examples/language-models/checkpoint/results/blueprint.txt)保留第一层的全部参数名。至于真实文件有没有存两份、加载时有没有遗漏，要等打开检查点。

## 参数量相同，网络计算就相同吗

假设你按上表把所有矩阵和向量都装对了。现在去掉 `config.json` 里下面三行，再看一遍参数清单，能从哪个张量找回这些数值和名字？

```text
rms_norm_eps  0.000001
rope_theta    1000000.0
hidden_act    silu
```

参数清单里找不到这三个设置。沿着同一行输入再走一遍，就能看见它们各自在什么地方决定了计算结果。

### RMSNorm 中的 epsilon

第一次归一化有一条能从检查点读出的增益向量 $w$。按[第 8 章的 RMSNorm](../transformer/residual.md)，还需要知道分母里加了多少。记输入这一行的均方为 $m$，输出通道 $j$ 得到

$$
y_j=w_j\,\frac{x_j}{\sqrt{m+\varepsilon}}.
$$

[这里的实现](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L209-L236)把 `rms_norm_eps` 加在根号内。能否忽略 $10^{-6}$，要看它和 $m$ 谁大。取一行全为 0.001 的数，增益全为 1。此时 $m$ 恰好也是 $10^{-6}$，输出每项约为 0.707。只把 $\varepsilon$ 换成 $10^{-5}$，同一项就变成约 0.302。这个构造让差别容易看见。要知道某份真实输入受多大影响，还得检查那一行的均方。

### RoPE 基数与旋转维度

现在查询和键已经投影出来了。要还原[第 7 章的旋转](../transformer/position.md)，需要知道哪两个坐标配成一对，每对转得有多快。沿 [Qwen2 的旋转模块](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L286-L342)找到[默认频率计算](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/modeling_rope_utils.py#L56-L68)。这份模型没有另设部分旋转比例，64 维全部参与。按[分半配对](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L61-L92)，通道 $r$ 与 $r+32$ 一对。

设基数为 $B$，每前进一个位置，第 $r$ 对转过的弧度为

$$
\theta_r=B^{-2r/64},\quad 0\le r<32.
$$

`rope_theta` 给出的是基数 $B$。这里取 1,000,000，[第 9 章的查表网络](../transformer/llama.md)取 10,000。先固定现在的 64 维，只换基数。第 0 对永远是 1 弧度，测它看不出区别。到第 8 对，步长从约 0.03162 变成了 0.1。两个位置只相隔一格，已经会用到这个差别。[下一章的真实权重](./parity.md#换错-rope-基数-第二个位置的读取就变了)能告诉我们，这点角度差够不够让一个头改为偏向另一列。

### 门控分支的激活函数

最后看那两路宽度相同的前馈投影。设两路在同一通道上分别输出 $a,b$。[前馈模块](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L45-L58)按 `hidden_act` 选择门上的函数，这里计算 $\operatorname{SiLU}(a)b$。当 $a=-1,b=2$ 时，传给降维投影的这一项约为 $-0.538$。若照搬普通 ReLU，得到的就是 0。换掉激活函数，三个矩阵的形状一处都不必改。

这几项都能从配置与实现中对上。还有一个直接决定查询能看见哪些列的选项，需要沿代码再往下查。

## 滑动窗口开关和实际可见列

这份配置同时写着

```text
use_sliding_window       false
sliding_window           32768
max_window_layers           24
max_position_embeddings  32768
```

按这里的方式构造，4.49.0 却会提示滑动窗口已启用，`eager` 可能没有实现它。回到源码，三个地方各自读了不同的条件。

- [发出警告的地方](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L233-L242)检查窗口数字是否为真及所选后端。32,768 足以触发这条消息。
- [注意力层](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L174-L181)在传递窗口参数前还会检查布尔开关和层号。本例开关为假，层号也只有 0 到 23。
- 进入这些层之前，主干已为它们准备因果掩码。在本次无填充、动态缓存的路径上，[构造四维掩码的函数](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2/modeling_qwen2.py#L732-L748)直接读取窗口数值。若窗口为 $W$，位置 $i$ 会额外遮掉 $j\le i-W$ 的列。

最后一条在什么时候才有影响？位置从零开始。到第 32,767 行，$i-W=-1$，连第 0 列也没有被窗口遮掉。下一行才会有区别。只调用掩码函数生成这一行，就能数出能读到的第一列和总列数。

| 位置 | 窗口 | 首列 | 列数 |
|---:|---:|---:|---:|
| 32767 | 32768 | 0 | 32768 |
| 32768 | 32768 | 1 | 32768 |
| 32768 | 置空 | 0 | 32769 |

因此在本例声明的 32,768 个位置以内，普通因果序列没有因这个窗口多丢一列。后两行刻意越过配置边界，只验证这一版函数的条件，不据此判断更长输入的模型质量、其他后端或其他版本的行为。

现在已经知道谁算出哪些行、每行多宽、能见到哪些历史。接着把四个输入位置变成几千个。[哪些东西会随之增长](./budget.md)，每次多写一个字又要读多少历史？
