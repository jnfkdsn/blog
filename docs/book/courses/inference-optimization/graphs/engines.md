---
description: 用 vLLM 0.11.2 的实际分派器和 TensorRT-LLM 的图键，解释相同批量为何可能需要不同的重放路径。
keywords: vLLM、PIECEWISE、FULL_AND_PIECEWISE、CudagraphDispatcher、BatchDescriptor、TensorRT-LLM、图缓存键、级联注意力、图内采样
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Dispatcher from './Dispatcher.vue'
</script>

# vLLM 与 TensorRT-LLM 如何选择一张可重放的图

都是四个输入词元，一批来自四条各解码一步的请求，另一批来自一条解码请求和三行预填充。投影可以执行在相同形状的矩阵上，注意力却可能需要不同的程序。如果将注意力留在图外，这两批又有机会共用同一组投影图。

这解释了为什么设计图缓存时，需要先决定**图里包含哪些工作**。缓存键是调用者给出的承诺。凡是映射到同一项的调用，都能用这一份记录正确执行。某个字段没写进键，可能因为它在引擎配置里已经固定，可能通过同一地址更新，也可能因为对应的工作根本不在捕获区域内。

## 从 vLLM 的五个键推导三条路径

[这个程序](../../../../../examples/inference-optimization/graphs/dispatch.py)直接调用 vLLM 0.11.2 的 [CudagraphDispatcher](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/cudagraph_dispatcher.py#L66-L149)，用最小配置单独运行它的建表与查询代码。设置候选规模 2、4、8，每轮最多四条请求，等长解码时每条输入一行，不启用 LoRA。策略 `FULL_AND_PIECEWISE` 为专用解码与一般批次准备两组键。

[批次描述](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/forward_context.py#L30-L55)有三个字段。第一个是送到这里的词元行数，已经可能包含填充。第二个标记这次能否按等长解码处理。第三个标记是否有活动的 LoRA 适配器。

- 整图路径只为等长解码建专用项。行数上界是每请求一行乘四条请求，因而只留下 2 和 4。
- 分段路径登记 2、4、8，第二个字段都置为假。这里的假表示这个入口可以处理一般批次，等长解码也可以用它。

<Dispatcher />

一般的查找顺序是先找整图的原键，再找放宽第二个字段的整图键，最后找分段的通用键。当前配置没有登记通用整图。若这次使用级联注意力，即把共同前缀和各自后缀拆开处理，分派器直接跳过两个整图检查。于是同样的四行等长解码，既可能得到 `FULL`，也可能得到 `PIECEWISE`。

把已经构造好的描述中的行数直接改成 5 会得到 `NONE`。这里没有自动向上取到 8 的步骤。完整引擎可能在更早的地方填充，不能由这个试验断言五行输入一定普通执行。同理，图表尚未初始化和没有登记的 LoRA 组合也都能得到 `NONE`，原因各异。

## 找到模式以后还差一次实例查找

把分派结果带到[执行包装器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/cuda_graph.py#L108-L210)。只有本次模式与这一层包装器的模式相符，才继续找对应描述的记录。没有设备图时，还要确认此刻允许捕获，然后建立实例。这份代码用 `weak_ref_tensors(output)` 保存用于重放的输出引用，捕获调用则返回原输出。保存引用并没有为每轮结果各做一份快照。已有图时，调试路径可以核对张量位置参数的地址，再调用 `replay()`。

所以[查询记录](../../../../../examples/inference-optimization/results/graphs/dispatch.json)能验证选择规则。要证明某轮真的重放，还应在相应包装器或设备轨迹里找到启动。即使输入地址检查通过，[前一章的旧取行表](./host.md)也能提醒我们，地址相同并不保证内容已经刷新。

## 把采样也纳入图，哪些批次会分开

看 TensorRT-LLM 的一个[固定版本](https://github.com/NVIDIA/TensorRT-LLM/blob/5b3970b537c85dd3e694fae5eac16f91166b65f7/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L147-L171)。在它的 PyTorch 执行器中，`KeyType` 除批量外还区分草稿长度、短序列模式、采样类型、上下文请求数等。沿着 [get_graph_key](https://github.com/NVIDIA/TensorRT-LLM/blob/5b3970b537c85dd3e694fae5eac16f91166b65f7/tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py#L744-L821) 读，可以看到它从本轮请求取实际草稿长度。在这条路径里各生成请求的草稿长度必须相同。混合批中若多条上下文请求的分块长度不同，函数可以直接返回 `None`。

这里有一个容易读反的名字。这个版本的 `SampleType.FULL` 把采样留给前向之后的普通调用，`FAST` 才把相应采样内核录进去。两者即使前向完全一样，记录的设备操作也不同。这个枚举和 vLLM 表示整图执行的 `FULL` 回答的是不同问题。

现在让同样的四个词元做两次前向。第一次返回分数给外部采样，第二次要在图里选出词元。如果只复用前向，可以沿用同一张图，在外面完成两种后处理。若复用的单位还包含选词，按行数命中就可能漏做一次采样。多加一个键字段与缩小捕获范围，是解决这项冲突的两种办法。此处对 TensorRT-LLM 的判断来自源码，尚未运行该引擎。
