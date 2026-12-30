---
description: 比较三类混批的图规格与实际重放对象，解释基础请求何时也占一种计算分支。
keywords: vLLM、LoRA、CUDA Graph、图分派、图重放
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import AdapterGraphs from './AdapterGraphs.vue'
</script>

# CUDA Graph 按适配器数量分派，为什么不同权重能重放同一张图

两条请求都用适配器 22，与一条用 11、另一条用 22，解码时都是两行输入。在这次运行中，它们重放了两张不同的图。把第二组里的 22 改成基础模型，两行输入却仍能重放原来的图。

## 运行时需要区分几类行

同一套设备缓冲可以先后装入不同适配器，行到槽的映射也可以在重放前更新。只要运算结构和地址仍适用，参数值不必固化在图里。但 LoRA 内核需要区分本批有多少类行。全批走基础投影、所有行都加同一份增量、部分行绕过增量，会提出不同的执行要求。

[分派计数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/lora_utils.py#L38)先取本批不同的适配器集合。没有任何适配器时返回 0。有适配器又有基础请求时，额外加 1，表示还要处理一类不加增量的行。设备能装两份适配器，分派计数却可以是 3。这里并没有多分配一份权重。

<AdapterGraphs />

## 从实际计数到候选图

本次单独启动一个进程，关闭模型编译，设置 `FULL_DECODE_ONLY`，解码请求数档位为 1、2、4。打开 `cudagraph_specialize_lora` 和 `specialize_active_lora`，两份设备槽得到的 [LoRA 捕获档位](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/lora/utils.py#L60)为 0、1、2、3。

[分派表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L232)会把实际计数映射到能容纳它的最小已捕获档位。若上限更大，按二的幂设置的档位之间可能留有间隔。保留更多档位可以让一张图只处理较少的类别，也增加了初始化和图存储的负担。这里没有测量专门化的性能收益。

三个请求中各有一条基础、11 和 22 时，首轮 99 行没有使用整图，第二轮三行解码选中容量 4、LoRA 档位 3。第四行只是填充。把三条请求反过来提交，这两个规格都没有变。换序仍需更新真实的行映射。

## 分派结果和重放对象分别验证

[采集程序](../../../../../examples/vllm/extensions/adapters.py)在引擎初始化后同时记录分派描述和实际调用的 `CUDAGraph.replay`。图按本进程第一次观察到重放的顺序编号。[记录](../../../../../examples/vllm/results/extensions/lora_graph.json)中，11、22、33 各自单独解码都重放了图 1。两种类别的双行批次重放图 3，两个 22 的双行批次重放图 4。图号只能在这次进程内比较。

## 两次输出都相同，也可能读错了权重

基础模型和 22 单独运行，都生成了 `[6588, 11]`。对照 `mixed` 和 `reverse`，交换这两条请求之后，返回列表按原下标逐项比较，居然也全部相同。若图重放错误地把两者的参数互换，检查两个生成编号这个办法根本识别不出来。

为此，即时执行进程还保留了各请求独算时的整行 logits。图实验不在捕获的层内插入数据回读。等[主干重放结束](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2249)，在[采样前的词表投影](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1820)取回结果。两条请求已经送回相同的 6588，因此第二次预测的输入历史也能直接比较。

| 三行混批的第二次预测 | 对自己的独算结果 | 故意交换独算参照 |
|---|---:|---:|
| 基础 | 0.01511 | 0.06015 |
| 22 | 0.01233 | 0.05636 |

表中是整行分数的相对二范数差。换序后，差异跟着各自的请求移动。两行都更接近自己的独算结果，能把这个具体的错配区分开。这里仍然没有观测到图内部的每一次权重读取。重放对象、生成编号和完整分数各自提供了一部分证据。
