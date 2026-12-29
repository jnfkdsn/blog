---
description: 追踪统一注意力调用中的副作用依赖，用物理步长、首层回读和 FA2 内核记录解释同批共享。
keywords: unified_kv_cache_update、unified_attention_with_output、reshape_and_cache_flash、FlashAttention-2、KV layout
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Stride from './Stride.vue'
</script>

# FlashAttention 如何在同一层先写 KV 再读取共享前缀

Y 的查询放在展平批次最前面，X 却要为它提供前 32 项键值。最容易想到的解决办法是先运行 X 的整次前向，再运行 Y。这样做会丢掉同批计算的机会。事实上，Y 在第 0 层只需要 X 在第 0 层的键和值，无须等待 X 完成其余 27 层。

## 两次操作之间为什么要传一个空张量

[Attention.forward](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L602-L648) 对于采用独立缓存更新的实现，先提交 `unified_kv_cache_update`，再调用 `unified_attention_with_output`。读代码时容易漏掉这条依赖，因为两次调用之间传递的张量没有一个元素。

第一项操作真正的结果在[缓存副作用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L844-L867)里。它根据层名从本次前向的上下文找出真实 KV 存储与 `slot_mapping`，调用后端的 `do_kv_cache_update`。第二项操作也按层名取得缓存。若只看可见的张量参数，很难看出它将读取前一个操作刚写入的内容。于是把第一项操作的返回值放入第二项的参数里。后者[进入函数就能丢掉这个参数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L887-L919)，图上的先后依赖却已经表达出来。

在本次直接执行、同流提交的计算中，前一个写内核完成后，读内核才能使用更新后的缓存。将来让编译器处理这段程序，仍要保留写后读关系。空张量本身不负责等待另一条 CUDA 流。多流执行还要另查同步关系。

## 从写槽 64 到实际的 K、V 分量

这次首层缓存的逻辑视图为 `[18,8,16,256]`，轴依次是物理页、KV 头、页内位置和拼在一起的 K、V 分量。[后端写入函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L1622-L1657)交换中间两轴，再将最后一轴按 128 切开。这样的视图操作保留原来的存储。要计算地址，必须读实际步长。

<Stride />

以页 $b$、KV 头 $h$、页内偏移 $u$、分量 $j$ 为例。[本轮记录](../../../../../examples/vllm/results/runner/together.txt)给出 K 的元素偏移

$$
32768b+256h+2048u+j.
$$

V 在相同坐标上再加 128。换算成字节还要乘 2。Y 的第一行写槽 64，落到页 4 偏移 0，头 0 的 K 起于元素 131072。[CUDA 写入内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/cache_kernels.cu#L341-L379)正是先从槽号拆出页和页内偏移，再结合步长定位目标。只保存形状而忽略步长，会得到另一种布局的地址。

## 从一次写入核对到整批设备调用

第一轮的 36 行全部写完后，实验立即按写槽回读首层的 K、V，同本轮实际传入的向量逐元素比较，两组都相等。随后 [FlashAttention 的变长调用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L1594-L1618)收到查询起点 `[0,3,36]`、有效键长度 `[35,33]`、对应块表与因果标志。Y 首个查询可见 $35-3+1=33$ 项，即共享的 32 项加自己的第一项。X 同一位置的私有键在另一张页，Y 无权看到。

留意这段源码中带 `FA4` 字样的[封装入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L105-L135)。本次实际传入的版本是 2。第一轮设备活动出现 28 次 `reshape_and_cache_flash_kernel` 与 28 次 `flash_fwd_splitkv_kernel`。第二轮和第三轮即使各只处理一行，这两类内核仍各出现 28 次，模板规格发生了变化。看到类名、看到函数参数和看到设备工作是三件事。

逐层写入依赖解释了为何可以在同一批里共享。首层回读检查本次地址和写入内容。按轮归集的设备活动说明对应内核确实启动。这些计数没有保存每层时间线，也不能从内核名中的 `splitkv` 反推出这条短请求实际分成了几个区间。
