---
description: 在 vLLM 0.11.2 的 FlashInfer 路径中追踪混合批次的请求边界、局部行指针与输出位置。
keywords: vLLM、FlashInfer、自定义算子、混合批次、split_decodes_and_prefills、请求分派、请求重排、输出归属、行指针
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Regroup from './Regroup.vue'
</script>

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

## 第二轮 C、A 为什么必须先换序

到[第 1 章的第二轮](../entry/sample.md)，四个输入行依次是 C 的三个提示词元和 A 的一个新词元。行指针为 `[0,3,4]`。从长度看，仍然有一个单行请求和一个三行请求。若直接把这份元数据交给上面的函数，实测返回 `(0,2,0,4)`。A 怎么也划进了预填充？

函数要找的是**解码前缀的终点**。它假设调用方已经把单行请求移到开头。第一段长 3，大于本例的阈值 1，便足以推断前缀为空，可以直接返回。我们故意略过了调用方的工作，才会让函数在后面还有单行请求时提前作出判断。

[模型运行器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L636-L659)会按后端要求调用[批次重排函数](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/utils.py#L873-L941)。这里用安装版函数，给它本轮的新增长度和已有历史长度，用只记录请求身份和进度的小对象接收交换操作。重排后得到 A、C，行指针为 `[0,1,4]`，再分组得到 `(1,1,1,3)`。真正的 [InputBatch.swap_states](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_input_batch.py#L501-L561)还要同步调整词元数据、页表和[每个请求的随机数生成器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_input_batch.py#L590-L598)。

<Regroup />

先只让请求换序。新行 0、1、2、3 分别取原行 3、0、1、2。A 的位置 16 和它的词元 6602 从末行移到首行，逻辑位置仍然是 16。若页已经分好，A 依旧写页 1 的槽 0。调换页表的两行即可让新的请求顺序指向原来的物理页，无须搬动旧历史。

再核对[教学执行器的两次独立运行](../../../../../examples/inference-optimization/results/model.json)。`python3 read.py reorder` 对照 `schedule` 与 `controls.reverse_turn`。这里先确定顺序，才向页池申请新页。C、A 的顺序下，C 先得到页 0，A 在原有页 2 之后续上页 1。换成 A、C，A 先取得页 0，C 靠页 1 存放新提示。若只按物理页逐项比较，就会把同一位置写到了不同页误认为历史改变。按请求和逻辑位置重新对齐后，所有有效 K、V 一致。

## 将整批的行号换成局部下标

混批时，前面一条解码请求占一行。预填充调用接收的是 `query[1:]`。在这份三行视图上，C 的第一行已经从全批行号 1 变成局部行号 0。因此[准备预填充元数据](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L839-L868)会先按解码**请求数**跳过前面的起点，再整体减去第一个保留下来的起点。

```python
local = ptr[num_decodes:] - ptr[num_decodes]
# [0, 1, 4] → [1, 4] → [0, 3]
```

页号数组却是整批共用的。以图中“先换序，再分新页”为例，A 用页 2 和 0，C 用页 1。把页号排成 `[2,0,1]`，请求的分页指针就是 `[0,2,3]`。源码紧接着对分页指针只切片，留下 `[2,3]`。在共用数组里取下标从 2 开始、到 3 之前的一段，恰好读到 C 的页 1。如果也把指针归零成 `[0,1]`，读到的就是 A 的页 2。判断指针是否要减去首项，先看它所指的数据有没有同时切掉前缀。

## 输出顺序由目的地址决定

沿着 [FlashInferImpl.forward](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1153-L1208) 往下看。普通独立存储的层先用 `slot_mapping` 写入新 K、V，再将视图限定到实际行。这里的写槽约定与后续是哪一类查询分开处理。沿本节限定的分支，可把调用关系简写为

```python
d = metadata.num_decode_tokens
if metadata.num_prefill_tokens > 0:
    prefill_wrapper.run(query[d:], cache, out=output[d:])
if d > 0:
    decode_wrapper.run(query[:d], cache, out=output[:d])
```

[预填充](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1229-L1250)的代码写在[解码](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flashinfer.py#L1315-L1356)前面。在第二轮的重排版中，先写 C 的三行，再写 A 的一行，最终输出仍按 A、C 排列。只要目的位置对齐，两个调用无须把结果拼接或反转。

注意力输出沿用输入行顺序，预测下一个词元用的是每个请求的末行。沿非投机路径看，[运行器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L1347-L1355)取 `query_start_loc[1:] - 1`，再[按这些下标取出隐藏向量](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2833-L2839)。对 `[0,1,4]` 计算，得到 `[0,3]`。因此第 1 章用错的取行表，在换序后恰好取对了两行。

同一轮里出现了两份 `[0,3]`。**预填充行指针**给出 C 在三行视图上的区间 $[0,3)$，3 已经越过最后一行。**取行表**给出在整批四行里要访问的两个下标，0 指向 A，3 指向 C。前一份描述连续的三行，后一份只取两行。

教学执行器随请求一起调整采样随机数以后，得到的内部编号是 `[11,882]`，先 A 后 C。外部若仍按 C、A 收取，就要交付 `[882,11]`。只改取行，不改归属，会把两个正确的编号分别发给错误的请求。

这段对照有两份独立证据。vLLM 在 CPU 上给出请求交换与分组边界。实际写槽、采样和结果对齐来自第 1 章的 Qwen3 教学执行器。上面的注意力分支按固定版本源码展开，本次没有运行完整 vLLM 前向。两类行数都大于零，也不能据此断定设备只启动两个内核。
