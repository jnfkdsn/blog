---
description: 沿 vLLM 的输出缓冲、前向上下文与 FlashAttention 调用，找出图中没有列出的缓存依赖。
keywords: vLLM、unified_attention_with_output、前向上下文、slot_mapping、FlashAttention
updated: 2026-12-28
pageClass: compact-tables
---

# vLLM 的注意力节点从哪里取得 KV Cache

前面的 `put` 和 `read_pages` 都把缓存作为张量参数传入。换一套接口，在图上有可能连 `pool` 这个参数都找不到。

下面沿 vLLM **v0.11.2** 的一条解码器注意力路径读源码。限定为后端接受输出缓冲、平台选用不透明算子，注意力层不共享其他层的 KV，输入有新的 K 和 V。再沿 V1 的 FlashAttention 实现检查读写。这里能确定的是这组条件下的接口与代码顺序。上一节的设备实验使用 FlashInfer，两者的执行记录不能混用。

## 算子把结果写进调用方给的输出缓冲

[`Attention.forward`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/layer.py#L387-L432) 在 `use_output` 路径上先分配输出，按头整理查询和输出的视图。`use_direct_call` 为假时，调用形式可以简写成

```python
torch.ops.vllm.unified_attention_with_output(
    query, key, value, output, self.layer_name)
return output.view(-1, hidden_size)
```

观察 `output`。算子接收它，不通过返回值交出新张量，调用方随后读取它的视图。[自定义算子注册](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/layer.py#L936-L976) 将 `output` 和可选的 `output_block_scale` 列入 `mutates_args`。抽象实现直接返回。现在可以理解为什么这里也适用前面那份没有返回值的写入实验。

不过，`key` 和 `value` 是当前新算出的行。旧历史和等会儿要写入的页池在哪里？若把上面五个实参逐个抄进一个单独的 Python 进程，即使形状、元素值、层名完全一致，也还不足以复现注意力输出。

## 层名把图中的调用接到本次前向上下文

[`get_attention_context`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/layer.py#L876-L905) 先取得运行时为这次前向安装的上下文，再做三件事。

1. 读取 `attn_metadata`。若按层保存在字典中，用 `layer_name` 找到当前层的元数据。
2. 从 `no_compile_layers[layer_name]` 取回实际的注意力层对象。
3. 用上下文里的 `virtual_engine` 从该层的 `kv_cache` 中选出缓存张量。

然后 `unified_attention_with_output` 把层、Q/K/V、缓存、元数据和输出一起交给 `self.impl.forward`。因此，层名相同只说明应该查询哪一层。它没有固定这次是哪批请求、页表指向哪里，也没有把缓存内容作为图常量保存下来。

| 信息 | 站在自定义算子调用处 | 进入注意力实现以后 |
|---|---|---|
| 当前输入与输出位置 | Q、K、V、`output` | 使用其中的有效行 |
| KV 存储 | 借助层名和上下文取得 | 对应虚拟引擎的缓存张量 |
| 本轮写到哪里 | 由运行时准备 | `attn_metadata.slot_mapping` |
| 每条序列能读什么 | 由运行时准备 | 页表、序列长度、查询边界与可见性条件 |

## 写入槽位和读取页表为何分成两套信息

在 [`FlashAttentionImpl.forward` 的写入处](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py#L587-L629)，实现先将缓存分成 K、V 两部分，再执行 `reshape_and_cache_flash`。这里用 `slot_mapping` 的长度确定参与写入的行数。因此即使 K、V 带填充，也要独立核对写槽映射的有效长度。只从 `key.shape[0]` 推算写入数量会出错。

从[模型执行器准备元数据的位置](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L1499-L1520)反查这条约定。在使用块表的路径，`slot_mapping` 先取前 `total_num_scheduled_tokens` 项，底层缓冲未使用的尾部填成 `-1`。同一个数也作为 `num_actual_tokens` 进入公共元数据。这里用到两种保护，视图长度限制当前调用看到的范围，尾部标记留给可能涉及填充的执行路径。不能照搬这个标记到本章的 Python 索引赋值，那里 `-1` 是有效的倒数第一个下标。

继续选不走级联注意力、`dcp_world_size` 为 1 的分支。[`flash_attn_varlen_func`](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py#L639-L681) 使用有效的查询和输出切片、K/V 缓存、`query_start_loc`、`seq_lens` 和 `block_table` 等。写入只要定位本次新增的几个槽，读取要找到每个查询的整段历史。比如 A 跨到位置 16，只需写一槽，却可能要沿两页读取 17 个位置。

## 只凭 FX 节点能把两次调用换序吗

考虑同一层的两次调用。第二次消费的词元事先给定，两个输出缓冲也各自独立。在显式张量参数之间未必能找到一条从第一次输出到第二次输入的边。若第二次查询需要第一次更新的历史，交换顺序可能让第二次查询读到旧值，因而无法保证答案不变。

这里有两个层次的保证。注册信息能告诉图变换，输出缓冲会变。运行时还得保证当前上下文与输入配套，旧历史在读取前有效，更新在后继消费前完成。后一个保证不能仅靠检查 `output` 的修改声明得到。反过来，缺少显式的缓存参数也不足以判定引擎有错误，还需要看执行器究竟允许哪些变换与并发。

回到本专题开头，同一份程序可以接受不同的取行下标、不同长度的输入，甚至完全不同的页表。守卫回答已有程序的适用条件，运行时则要让每次调用看到正确的数据和状态。接下来研究图分区时，穿过切口的除了值，还有这类必须保留的执行次序。
