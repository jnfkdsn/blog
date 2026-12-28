---
description: 在 vLLM 0.11.2 的 FlashInfer 路径中追踪混合批次的请求边界、局部行指针与输出位置。
keywords: vLLM、FlashInfer、自定义算子、混合批次、split_decodes_and_prefills、请求分派
updated: 2026-12-28
pageClass: compact-tables
---

# vLLM 的同一个注意力算子怎样分派解码和预填充

[第 7 章](../capture/vllm.md)跟踪到 `unified_attention_with_output` 从上下文拿出层对象、KV Cache 和元数据。如果包装程序每次都调用它，甚至每次的 Q 都是四行，还可能执行不同的程序吗？

在 vLLM 0.11.2 里，决定至少分两次作出。模型初始化的时候确定这一层用哪个后端。到了具体的一批请求，选好的后端再依照元数据安排工作。我们沿普通的单卡 FlashInfer 路径往下读，暂时排除共享前缀的级联注意力、TRT-LLM 路径、投机解码和上下文并行。

## 实现对象在模型层创建时确定

[Attention 的构造函数](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/layer.py#L281-L318)允许传入指定后端。如果没有指定，就调用 [get_attn_backend](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/selector.py#L71-L102)，将头宽、数据类型、KV 存储类型、块大小等信息交给选择逻辑。得到后端类后，再取 `get_impl_cls()` 并构造 `self.impl`。这一步确定了从哪份实现代码继续追踪。

设这一层已经选中 FlashInfer。`self.impl` 不变，并不要求每次都调用同一个执行对象。运行前还有一份描述当前批次的元数据。它要回答前多少个请求适合按解码处理，这些请求合计占了多少输入行。

## 都是四行，行指针给出三种切法

先按短查询在前的约定排好请求。`query_start_loc_cpu` 是各请求在本次输入里的起点，最后补一个总行数。相邻项作差得到新查询长度。这里把解码阈值设为 1。[FlashInfer 的元数据构造](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L646-L666)调用 [split_decodes_and_prefills](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/utils.py#L818-L870)，要求前面的解码请求具有统一的新查询长度。

[groups.py](../../../../../examples/inference-optimization/partition/groups.py) 把三个行指针交给安装的原函数，在 CPU 上取得[四个返回量](../../../../../examples/inference-optimization/results/partition/groups.json)。前两个数以请求为单位，后两个数以新增行为单位。

| 行指针 | 解码请求 | 预填充请求 | 解码行 | 预填充行 |
|---|---:|---:|---:|---:|
| `[0,1,2,3,4]` | 4 | 0 | 4 | 0 |
| `[0,1,4]` | 1 | 1 | 1 | 3 |
| `[0,2,4]` | 0 | 2 | 0 | 4 |

第二组对应[第 1 章的 A、B](../entry/rows.md)。A 新增一行，B 新增三行。这里的“解码”和“预填充”指执行分组，不能据此判断请求在业务上是否第一次出现。B 已经有历史，也可以按多行预填充执行。若允许一次解码验证多行，一个解码请求还可能占多个输入行。这张表里每个请求至少有一行，且解码阈值为 1，所以解码请求数必然等于解码行数。放宽阈值后就失去了这项保证。

## 将整批的行号换成局部下标

混批时，前面一条解码请求占一行。预填充调用接收的是 `query[1:]`。在这份三行视图上，B 的第一行已经从全批行号 1 变成局部行号 0。因此[准备预填充元数据](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L839-L868)会先按解码**请求数**跳过前面的起点，再整体减去第一个保留下来的起点。

```python
local = ptr[num_decodes:] - ptr[num_decodes]
# [0, 1, 4] → [1, 4] → [0, 3]
```

页号索引的基准未必也变。源码紧接着对分页指针只切片，仍可指向共用的物理页编号数组。是否减去首项，取决于指针所指的那份数据有没有同时切掉前缀。把所有形式相似的数组统一归零，会让请求从另一段历史开始读取。

## 输出顺序由目的地址决定

沿着 [FlashInferImpl.forward](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1153-L1208) 往下看。普通独立存储的层先用 `slot_mapping` 写入新 K、V，再将视图限定到实际行。这里的写槽约定与后续是哪一类查询分开处理。沿本节限定的分支，可把调用关系简写为

```python
d = metadata.num_decode_tokens
if metadata.num_prefill_tokens > 0:
    prefill_wrapper.run(query[d:], cache, out=output[d:])
if d > 0:
    decode_wrapper.run(query[:d], cache, out=output[:d])
```

[预填充](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1229-L1250)的代码写在[解码](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1315-L1356)前面。第二组里先写 B 的三行，再写 A 的一行，最终输出仍按 A、B 排列。只要目的位置对齐，两个调用无须把结果拼接或反转。

本节直接执行了分组函数。局部指针按源码复算，写入与分支来自固定版本的源码阅读。表中两类行数都大于零，只能说明这条路径需要处理两段工作，不能当作设备上恰好启动两个内核的记录。要进一步判断更换页表后哪些准备工作还能沿用，接下来要研究的是包装对象里的注意力计划。
