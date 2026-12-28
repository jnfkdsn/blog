---
description: 对照 vLLM 编译缓存、动态维、守卫过滤和图分派，从第一层 QKV 推导注意力边界与图实例数量。
keywords: torch.compile、vLLM、CUDA Graph、PIECEWISE、分段重放、分图、图分段、57 段、203 个图实例、动态维、守卫
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import GraphParts from './GraphParts.vue'
</script>

# vLLM 的模型分图与多规格 CUDA Graph 捕获

调度器交付 33 行。模型执行器选择 64 行的重放规格。这两种行数都进了模型，却在不同的地方起作用。

## 符号程序与固定规格各管什么

[实验配置](../../../../../examples/inference-optimization/deploy/runner.py)选择 Inductor 和 `PIECEWISE`，不额外指定固定尺寸编译，令可捕获的行数为 1、2、4、8、16、32、64。[输入行数选择](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2280-L2302)对覆盖范围内的行数向上补齐。第一轮得到 64，第二轮恰好是 4。超过最大规格的输入还可以走非重放路径，前提是本来就在这套运行时能处理的范围内。

先沿模型类找到动态维的来源。[Qwen3Model 的装饰器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/models/qwen3.py#L241-L250)把 `input_ids` 的第 0 维、`positions` 的末维列为动态维。第一次编译前，[装饰器实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/decorators.py#L298-L314)对实际输入调用 `mark_dynamic`。所以即便在外层读到 `torch.compile(dynamic=False)`，也不能把已经显式标记的维度当作固定常量。

编译缓存中，主干输入是含符号长度 `s72` 的整数向量。符号可以贯穿多层。它让生成的程序能表达不同长度的计算。同一段程序在捕获成 CUDA Graph 时，仍要为当次的网格、地址、参数和依赖固定一份工作。可以先有**一个带符号的程序**，再从它得到**多个可重放实例**。

在一般的 `torch.compile` 用法中，读者可能会去找一条检查 `s72 == 64` 的 Dynamo 守卫。这个版本的 [vLLM 编译封装](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/wrapper.py#L81-L118)在非 `STOCK_TORCH_COMPILE` 的分支设置 `guard_filter_fn`，过滤 Dynamo 守卫。本次正走这条分支。运行时仍然要准备满足约定的张量，检查批次描述能否命中[已登记的图键](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/cudagraph_dispatcher.py#L118-L148)。在这条路径上，批次规格不匹配时能否重放，应查分派器和前向上下文。不能期待某条通用守卫替它纠正错误页表。

## 第一个切分点在第 0 层注意力

按[实际编译产物提取的结构](../../../../../examples/inference-optimization/results/deploy/engine/structure.json)，第 0 段先完成嵌入查表、归一化和 QKV 投影。查表得到每行 2048 个数。三个投影合在一次矩阵乘里，输出宽度为

$$
16\times128 + 8\times128 + 8\times128=4096.
$$

前 16 个头是查询，键和值各有 8 个头。程序拆出三部分，再对查询和键执行相应的归一化与旋转位置编码，准备接收注意力输出的缓冲区。到这里，第一轮的查询形状为 `[64,16,128]`。

下一段调用 `vllm.unified_attention_with_output`。它需要本批有效行数、各条序列的长度、页表和写槽。这些运行时信息随请求改变。这里选择把注意力放在两段可重放工作之间，让它每轮按本次元数据执行。自定义算子可以在捕获的程序里作为一个节点出现，也可以成为后续切分的边界。这个边界来自所选后端策略，[vLLM 还有其他图模式](https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/)。

## 中间一段为什么跨越两层

第 0 层注意力返回后，下一段的四个线性层输出宽度依次为 2048、12288、2048、4096。前三个对应注意力输出投影、前馈门与上投影合并、前馈下投影。最后一个 4096 已经是**第 1 层的 QKV**。中间还有残差、归一化、门控等操作。

若把每个 Transformer 层当作一段，会把上一层后半段和下一层前半段之间画上一条实际不存在的分界线。真正把两段分开的，是下一次需要单独调用的注意力。

<GraphParts />

28 次注意力之间有 27 个中间段。再加开头和结尾，共 29 个可捕获段。整张分段程序含 $29+28=57$ 个子图。本次每个可捕获段都准备了七种规格，捕获计数为 $29\times7=203$。处理一批只取其中一个规格，沿前向走过 29 次图启动。203 描述的是启动阶段准备过多少实例。

[缓存摘录程序](../../../../../examples/inference-optimization/deploy/structure.py)从实际的 `computation_graph.py` 取出子模块及线性层形状，从编译缓存索引读出 29 项产物。计数器还要分时看。命中已有磁盘缓存的进程，`num_inductor_compiles` 可以为零，仍然有刚捕获的 203 个图。磁盘上的编译结果能重用，并没有把上个进程的设备地址一同带过来。

## 运行时如何接回每层变化的历史

[执行器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2750-L2810)准备好批次描述，分派得到运行模式和匹配的键，再把模式、描述和注意力元数据交给前向上下文。各段的[图封装](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/cuda_graph.py#L111-L215)据此选择普通调用、捕获或重放。模型的层序没有改变，变化的是每段工作如何提交。

本次注意力记录中 `cascade=false`，额外的 `scheduler_metadata` 为空。查询偏移、长度、页表、写槽却都在。额外调度表、重放实例和每轮的变长输入描述是三件不同的事。要判断本次注意力实际读了多少行，需要走进这个分段边界。
