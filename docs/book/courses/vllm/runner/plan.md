---
description: 由两条请求的块表推出页指针、页索引和尾页长度，对照预填充、解码包装器与设备内核名称。
keywords: FlashInfer、paged_kv_indptr、paged_kv_indices、paged_kv_last_page_len、plan、run、workspace
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Plan from './Plan.vue'
</script>

# FlashInfer 怎样规划分页注意力并复用工作区

仍然是同一批 Y、X。两条请求使用同一个模型，每一层的查询和键值内容都不一样，但请求分段、有效序列长度和逻辑块到物理页的关系相同。这部分信息可以在一批开始时先整理好，多层调用共同使用。

[FlashInfer 论文](https://arxiv.org/abs/2501.01005)讨论了动态请求带来的工作划分问题。长度相差很大的序列若各交给一个等大的执行单元，短请求处理完了，长请求可能还有许多页。分开准备执行计划和使用计划，给后端留下按长度、页和头组织并行工作的机会。下面具体看这版 vLLM 与本机 FlashInfer 的接口。

## 把两行块表变成连续页号

每条请求占的页数为 $\lceil L/16\rceil$。Y 有 35 项，X 有 33 项，都是三页。把两个请求的有效页号连接起来，得到 `[1,2,4,1,2,3]`。页 1、2 各出现两次，并没有复制页面内容。这个数组存放的是引用。

[元数据构造函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1824-L1865)给每条请求的页数做前缀和，得到 `paged_kv_indptr=[0,3,6]`。对请求 $i$，在页号数组中切出相邻两个起点之间的区间。最后一页有效项数另存为 `[3,1]`。只要非空，页数 $n$ 与末页长度 $u$ 就能恢复总长 $16(n-1)+u$。当长度恰为 32，最后一页的有效长度是 16。直接用余数 0 会少算一整页。

<Plan />

第一轮还要传查询偏移 `[0,3,36]`。它和页偏移恰巧都以 0、3 开头，单位却分别是输入行和页引用。把两组数组互换，第二条请求就会被截成三行，或者试图访问第 36 个页号。

## 分离批次规划 plan 和逐层执行 run

构造器先根据查询长度等条件做[前后段划分](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1917-L1936)。[第一轮的真实元数据](../../../../../examples/vllm/results/runner/flashinfer.txt)给出的解码请求数、预填充请求数和两段行数为 `[0,2,0,36]`。接着 [prefill_wrapper.plan](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L2252-L2282)接收两套偏移、页号、末页长度、头数、维度、页长、因果性和精度。此时没有传入第 0 层的 Q，也不可能已经求出任何一个注意力输出。

当某一层实际执行时，这一层先[更新它自己的缓存](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L3363-L3416)，再提供这层的查询和缓存给 [run](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L2941-L2976)。需求变化时计划也要更新。第二轮只剩 X，长度 34，本次追加一项，划分变成 `[1,0,1,0]`。第三轮仍只有一行，已有的有效长度却又增加。即使复用了包装器对象，不能把“对象还在”理解成“旧长度仍可用”。

## 预填充与解码怎样共用一块工作区

执行计划和内核还需要临时空间。沿[预填充包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1740-L1749)和[解码包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1798-L1817)的构造参数往回找，两处都调用同一个构造器的 [`_get_workspace_buffer`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1552-L1584)。只有成员为空时才分配缓冲区，已有缓冲区就直接返回。分配时还会按当前批次的词元预算、查询头数和头维估算所需空间。

本机两个包装器的工作缓冲区均为 413138944 字节，即 394 MiB。大小相等仍可能是两块不同的存储。[观察程序](../../../../../examples/vllm/runner/backend.py)保留首次看到的缓冲区，用 `is_set_to` 检查后续张量的底层存储、起始偏移、形状和步长是否都一致。相同的视图在本进程里记为同一个编号。[三轮记录](../../../../../examples/vllm/results/runner/flashinfer.txt)中，第一轮的 `prefill.view` 和后两轮的 `decode.view` 都是 0。

因此这次统计两个包装器的这项空间只计一次。它比 32 MiB 的 KV 预算还大，却不能再乘 28 当作逐层独占开销。容量也没有告诉我们本次执行实际读写了多少字节。

## 为何解码时仍然看见 Prefill 内核

第二轮元数据明确记录 `BatchDecodeWithPagedKVCacheWrapper`。对应这一轮的 GPU 活动却出现 28 次 `BatchPrefillWithPagedKVCacheKernel`。这两个名字描述了不同层次。

vLLM 在[构造解码包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1798-L1817)时启用了 `use_tensor_cores=True`。本机 FlashInfer 0.7.6.post1 的 `flashinfer/decode.py` 在相应实现分支中通过 `get_batch_prefill_module` 取得模块。单行查询本来就能看成追加长度为 1 的变长注意力。外层可以专门为解码整理参数，内层仍然共享能做这类矩阵运算的内核。因而按内核名里是否有 `Prefill` 来统计请求阶段，会把这两轮解码全算错。

两种后端这三轮给出的词元相同。仅凭这些结果，不能断言全部 logits 相等，也无法排出性能名次。[采集程序](../../../../../examples/vllm/runner/backend.py)在每轮同步并复制了首层数据。测延迟时需要移除这些观察操作，控制预热、缓存、形状和采样，再设立独立的计时运行。
