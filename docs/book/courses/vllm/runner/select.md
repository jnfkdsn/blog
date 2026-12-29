---
description: 从注意力层构造追到 CUDA 平台的候选与配置校验，比较指定实现和自动选择，再用头维反例检验支持边界。
keywords: AttentionBackend、AttentionImpl、AttentionSelectorConfig、FlashAttention、FlashInfer
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Backend from './Backend.vue'
</script>

# vLLM 怎样为 Qwen3 选择注意力后端

Qwen3 的前向只写了一次 `self.attn(q,k,v)`。为何运行时有的批次进入 FlashAttention，有的实验却可以换成 FlashInfer？先区分三个时刻。构造层时要选出能处理这种模型和设备的实现。每轮要把变动的批次翻译成这个实现需要的数据。到了某一层的某一次调用，后端还会按照本次查询形状等条件分派设备工作。

本章在同一张 RTX 4060 Laptop GPU 上分别启动两次引擎。模型、单卡、BF16、16 项一页、eager 和[同批共享的 X、Y](./pages.md)全部相同。一次使用自动选择，一次显式指定 `FLASHINFER`。两次都在模型启动完成后才开始采集设备活动。

## 构造注意力层时已经知道哪些约束

[Qwen3Attention](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L176-L212)给通用 `Attention` 传入本地头数、头维、缩放、KV 头数和缓存配置。[层构造函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/attention/attention.py#L381-L416)调用 `get_attn_backend`，将这组条件交给[选择器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/selector.py#L111-L230)。此时还没有第一个用户请求，更无从知道未来某轮会有 36 行。

普通的全注意力、滑窗、MLA 对缓存形状和历史读取的要求不同。即便数学定义相同，头维、模型数据类型、缓存类型、块大小和平台能力也可能使某个后端不可用。后端的[配置验证](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backend.py#L296-L375)要把这些条件合起来判断。下面只单独改变其中一项。

<Backend />

[CPU 实验](../../../../../examples/vllm/results/runner/classify.txt)直接调用 [FlashAttention 的头维检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flash_attn.py#L582-L592)与 [FlashInfer 的支持列表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L874-L885)。在测试的三个头维中，96 只通过前者，128 两边通过，130 两边都不通过。头维为 96 的模型即使和 Qwen3 使用完全相同的页长，也不能沿用这次 FlashInfer 选择。这里没有尝试用不匹配的头数强行装载 Qwen3 权重。

## 自动选择和指定实现怎样处理失败

在[当前 CUDA 优先次序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/platforms/cuda.py#L155-L178)中，本机这类普通因果注意力先考虑 FlashAttention，再考虑 FlashInfer，另有其他候选。换成不同代际的设备或改变注意力类型，顺序会变。默认顺序给出工程偏好，选择器没有为这两条请求各跑一遍再挑耗时最低的实现。

显式指定时，读 [get_attn_backend_cls](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/platforms/cuda.py#L462-L507) 中的提前返回和异常分支。若后端无法导入或校验给出不支持的原因，调用会报错。若校验通过，返回所选类。自动选择再去收集有效候选。这一区别有助于解释两种现象。设备能运行模型，不保证它能使用指定实现。日志中已经选择实现，也不保证后续的即时编译、工作区分配和真实前向都会成功。

## 启动选择、首层调用与实际设备活动

[默认运行](../../../../../examples/vllm/results/runner/together.txt)的 `runner.impl` 是 `FlashAttentionImpl`，[指定运行](../../../../../examples/vllm/results/runner/flashinfer.txt)是 `FlashInferImpl`。观察程序读取首层实际对象，接着记录它收到的元数据和每轮设备内核。每个证据都有自己的范围。比如同一进程的采样器也能使用 FlashInfer，光在启动日志里搜到这个词，无法回答注意力走了哪条路径。

两次运行第一轮，Y 都收到 82，X 都收到 279。要判断前 32 项如何在该轮安全共享，必须接着看缓存更新与注意力调用之间的依赖。

## 两种后端的预热如何影响空闲槽顺序

这两次运行还给出一个意外的对照。看正式提交前的 `available.free`。默认组为 `[0,1,2,3]`，另一组为 `[0,1,3,2]`。两边都没有活动请求，第一次登记 X 时却一个取得槽 3，另一个取得槽 2。

后者的启动日志记录了 [FlashInfer 混批预热](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/warmup/kernel_warmup.py#L115-L125)。这项预热[默认用 16 行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/warmup/attention_warmup.py#L15-L29)，在当前容量下先准备一条解码请求，再让它和一条预填充请求同行，最后[一起清理](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/warmup.py#L469-L487)。按源码推演，先取走 3、2，清理时按内部号顺序先还解码的 3，后还预填充的 2，恰好得到第二种顺序。这里采集的是预热完的空闲表，预热内部步骤来自源码。

若复查程序假定所有空槽必定从小到大排列，第一轮就会报错。两边都从各自的空闲表重建，执行次序同为 Y、X，输入位置与写槽也一致。**空闲槽的集合相同，不保证下一次取出的槽号相同。**
