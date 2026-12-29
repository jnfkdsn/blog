---
description: 追踪零元素返回值和输出参数，辨认图中的顺序约束与隐含的 KV 状态。
keywords: vLLM、kv_cache_dummy_dep、写后读、FX
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import OrderEdge from './OrderEdge.vue'
</script>

# KV 写入怎样在 FX 图里先于注意力读取

B 的最后一个位置刚算出键和值。当前查询可以看到自己，因而本次注意力就可能需要这份新数据。第 13 章的 FlashAttention 路径从页池读取键值时，槽 48 里应当已经是 B 的第 17 项。

看[主干图的第 289–291 行](../../../../../examples/vllm/results/compile/backbone.txt)。把暂存变量改回它们的用途，得到三句几乎能独立读懂的代码。

```python
dep = update(key, value, layer_name)
attention(query, key, value, out, layer_name, kv_cache_dummy_dep=dep)
hidden = out.view(-1, 2048)
```

三句之间传递了两种结果。第一次调用交给第二次的是一个空张量。第二次调用返回 `None`，第三句却能读到整块注意力输出。

## 共享输入不能规定两个消费者的顺序

设 $W$ 表示写页池，$R$ 表示从页池取数。仅按参数 `key`、`value` 画边，投影和变形都在 $W$ 与 $R$ 之前。两个调用共同依赖投影，彼此仍可以并列。即使它们拿到完全相同的键值，$R$ 也可能从另一个地址读到旧内容。真正需要的是对槽 48 的**写后读依赖**。

选一个极端情形。注意力只允许读一个位置，softmax 权重必为 1，输出直接等于读到的值。此时错误顺序造成的差异与点积、舍入无关。

<OrderEdge />

这个反例还说明为什么只比较前向结束时的页内容会漏掉错误。读先发生，写最终也能成功。出错的是已经用旧值算出的隐藏表示。

## 零个元素也能连接两个调用

[写入的注册](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L844-L882)声明 `mutates_args=[]`。传入的键和值是源，目的缓存经由上下文找到，不在这份参数表里。只看有哪些显式参数被修改，无法重建对缓存的访问关系。更新返回 `key.new_empty(0)`，让读取节点把它列为输入，就在图中添加了 $W\to R$。读算子[进入函数后立即丢弃它](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L884-L926)。它的用途在调用发生以前就完成了。

这条边既把写入留在读取所需的计算里，也约束了合法的节点次序。设备上还要兑现这样的次序。此例的两次提交遵循同一流的先后关系。若换成独立的流，仍须建立跨流依赖。空张量里没有完成标志，读它也不会让 CPU 等到 GPU 完成。

`out` 走的是另一种约定。注意力把数据写到调用方先分配的空间，注册时把 `output` 列为会修改的参数。图中注意力节点的普通返回值标成 `num_users=0`，后面的 `view` 用的是原来的 `out`。删掉所有普通返回值无人使用的调用，在这里会直接删掉计算。

## 哪些后端需要这条边

[Attention.forward 的分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L628-L646)先问后端的前向是否已经包含更新，再看这一层是否借用别层的 KV，最后检查 K、V 是否存在。本次路径单独调用更新。若一个算子把两步一起完成，内部仍然要保证顺序，FX 图却可能只看到一个调用。

[下一篇](./split.md)对照两份这样的图。注意力附近的调用数变了，分段总数依然可以相同。
