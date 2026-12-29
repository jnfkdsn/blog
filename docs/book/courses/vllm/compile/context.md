---
description: 从 FX 节点的输入回查 ForwardContext，区分显式张量、运行时状态和假实现的职责。
keywords: vLLM、ForwardContext、自定义算子、FakeTensor、slot_mapping
updated: 2026-12-29
pageClass: compact-tables
---

# 自定义注意力算子怎样取得当前批次的页表

[首层的 FX 节选](../../../../../examples/vllm/results/compile/backbone.txt)里，更新缓存的调用近似只有三个输入。

```python
dep = unified_kv_cache_update(key, value, layer_name)
```

第 11 章计算写入位置时需要页表、请求边界和逻辑位置。这里的 `key` 和 `value` 都是待写数据，`layer_name` 在每批又都指向同一层。若让这三个输入自己决定地址，同一层就只能反复覆盖同一片历史。

## 先按请求寻址，再按层取数据

页表在调用主干之前已经发挥过一次作用。[prepare_attn](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1750-L1772)从常驻状态中收集本批使用的块表，并按输入行计算 `slot_mappings`。对于页长 16 的单组缓存，给定请求 $r$ 的逻辑位置 $p$，把页表记为 $P$。写槽为

$$
16\,P[r,\lfloor p/16\rfloor]+(p\bmod 16).
$$

例如 B 的位置 16 在页表 `[2,3]` 上对应槽 48。它在展平输入中排第 32 行，所以是 `writes[32]` 等于 48。[本批文件](../../../../../examples/vllm/results/compile/cold.json)同时保留了这几个量。更新算子可以直接消费结果，无需重新知道这一行属于 B。

注意力读取时却要访问一段完整的前缀。只知道当前写槽 48，无法推回前 16 项存在哪一页。运行器因而还要把块表、长度等信息交给[注意力元数据构造过程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2140-L2167)。写入映射与供查询使用的块表可以同时出现，各有原因。

## 调用栈中的另一条输入路径

在本批的分段执行路径上，[运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2251-L2289)进入 `set_forward_context` 包围的作用域，再调用模型。可以把它读成如下省略了并行参数的伪代码。

```python
with set_forward_context(metadata, config, slot_mapping=slots_by_layer):
    hidden = model(input_ids=ids, positions=positions)
```

[ForwardContext](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/forward_context.py#L137-L185)保存这次前向所用的信息。每次进入作用域设置上下文，离开后[恢复原来的上下文](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/forward_context.py#L259-L283)。这使相同的层可以在不同调用中取到不同的批次信息。

[`get_attention_context`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L800-L842)据层名取出四样东西。层对象提供后端实现和该层自己的 KV 存储，注意力元数据说明本批如何读，写槽映射说明本批如何写。同一缓存组的层可以使用相同槽号。第 0 层和第 1 层在槽 48 保存的向量仍属于各自的层。图中 `LayerName` 形式的参数正好把节点接回这套查找过程。

从这个角度看，模型的调用参数表只列出了一部分依赖。若直接把分段图中的节点复制到一个脱离运行器的脚本，即使 Q、K、V 的形状完全正确，仍可能缺少有效的前向上下文。

## 跟踪时怎样经过一次写入

跟踪需要知道调用之后能拿到怎样的张量，未必需要在那一刻写入实际的历史。看[更新算子的真实实现和假实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L844-L882)。前者找到对应层，存在映射时调用后端写缓存。后者只构造一个形状为 `[0]`、设备和类型与键相同的张量。这样后续节点可以继续进行形状推导。

真正执行普通分段时，层和映射要能查到。整段设备图重放时，捕获中提交的 GPU 工作直接再次执行，不能指望 Python 每次重新取一份上下文。第 25 章会回到[那些地址里的内容怎样换批](./buffers.md)。

现在还剩一个疑点。假实现返回了零个元素，真实实现也返回零个元素。既然查历史靠的是另一条路径，这个返回值还有什么用途？[下一章从一次写后读的先后关系回答](./dependency.md)。
