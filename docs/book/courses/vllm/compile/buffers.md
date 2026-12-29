---
description: 对照五个真实批次中同址缓冲的内容变化，沿输入准备和模型入口追踪页表、长度与写槽。
keywords: vLLM、CUDA Graph、静态地址、页表
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Refresh from './Refresh.vue'
</script>

# 重放没有传入张量，新的页表怎样送到 GPU

在[运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2241-L2250)里，FULL 路径只有一句 `run_fullgraph(batch_desc)`。再进入[图管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L603-L617)，最后调用 `self.graphs[desc].replay()`。两处都没有传词元编号，没有传位置，也没有传页表。若上一批输入了 6602，而下一批要输入 25，这个变化发生在哪里？

## GPU 指令保留地址，地址里的数据可以更新

设捕获时内核接收输入地址 $a$ 和长度 1。重放的工作仍然从 $a$ 取一项。在 Python 中把变量名重新指向一个存有 25 的新张量，不会把设备图中原来的 $a$ 改成新地址。把 25 写进 $a$，并让读取在写完之后发生，原来的指令就可以处理新的词元。

在[五步观测](../../../../../examples/vllm/results/compile/cold.json)中，`buffers` 将相同的 `data_ptr()` 记为同一个小整数。第 0 层 KV 页池记为 5，页表缓冲记为 3。让这些对象保持不动，切换它们描述的请求。

<Refresh />

同一个物理槽 48 先后被 B、A 和 D 写过。B 的第二页不满，完成之后它对应的页可以重新分配。A 继续解码时拿到的第二页也恰好是 3。A 的第二页同样未满，用完后也交回了页池。D 是从头开始的新提示，页 3 成了它的第一页。页号碰巧相同，前缀、逻辑位置和页面所有权都发生了变化。

## 哪些准备仍然每步执行

[输入准备](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1750-L1772)按本批请求收集页表，再按位置计算写槽。以 A 的续写为例，它在位置 16，需要读取逻辑页 0 对应的页 1，并向逻辑页 1 对应的页 3 写入。只把当前写槽改为 48、沿用 B 的表 `[2,3]`，会写对位置、读错历史。若表正确却把长度留在 16，又可能漏掉当前这项。三种数据表达的是同一次状态转换。

进入 FULL 分支以前，运行器仍调用[元数据准备](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2140-L2169)。它把本批的块表、写槽、序列长度等交给所选后端。捕获时引用到的缓冲要及时刷新，供当前这次 GPU 执行读取。分段重放则沿父图再次进入注意力调用，可以通过[前向上下文](./context.md)取得当前数据。

[地址观测](../../../../../examples/vllm/compile/run.py)只覆盖准备结束时的六个对象，不能据此宣称每个内核的所有参数都已验证。分段包装器还有一项[调试检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L356-L371)，直接比较传入张量地址与捕获时的记录。它也只看得到这一组显式参数，无法判断页表第一个元素应该是 1 还是 2。

## 填充行也需要写入约束

首批按 64 行执行，`writes` 有 64 项。前 33 项为有效槽号 16 到 48，余下 31 项均为 −1。填充也会经过一部分算术计算。更新后端必须识别无效槽，避免把这些行的结果写进真实历史。输出端只取第 15、32 行，解决不了输入端额外写入的问题。

地址稳定只是这一机制的一半。另一个问题出现在返回之后。[保存这个张量，能否留住这次结果](./lifetime.md)？
