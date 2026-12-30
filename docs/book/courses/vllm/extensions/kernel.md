---
description: 沿配置解析、线性层选择、设备能力和行数分派追查真实内核，区分回退与拒绝。
keywords: vLLM、AutoAWQ、Marlin、内核选择、反量化
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import KernelPath from './KernelPath.vue'
</script>

# 配置写着 AWQ，实际执行的是哪个内核

把同一目录交给两个进程。它们都报告 `auto_awq`，读取了相同的四位整数、零点和尺度，设备也是同一张 RTX 4060 Laptop GPU。一个进程在首层投影中调用 Marlin，另一个进程有时会先生成一整张浮点权重。

第二个进程是有意构造的对照。想用它解释第一个进程的行为，先要找到两者在哪一次选择上分开。

## 从模型配置到线性层实现

1. **识别格式。** 文件标记 `quant_method="awq"`，位宽 4，组长 128，有零点。固定版本的[配置解析](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L280)在这里得到 `AutoAWQConfig`。显式传入某些旧名称也可能被归到这个配置。看到启动日志中的名字还不能认定使用了哪个 GPU 内核。
2. **检查这一层。** [线性层选择](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L305)考虑跳过列表、平台、精度与组长，还要检查分区形状和批次不变性设置。这里使用 FP16 激活，输出头不量化，默认的融合投影进入 `AutoAWQMarlinLinearMethod`。
3. **选择实现。** 该方法创建分区权重时，还会把层形状、打包类型、尺度分组和零点交给[混合精度内核选择器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/kernels/linear/__init__.py#L1030)。它按当前平台和后端设置筛选候选，逐项检查设备能力及层配置。[本机记录](../../../../../examples/vllm/results/extensions/marlin.json)在这一步确认是 `MarlinLinearKernel`。Profiler 在实际启动的设备工作里也看到了 `marlin::Marlin`。

[控制进程](../../../../../examples/vllm/extensions/lowbit.py)只在本地进程拦截第二步，把本来会返回的 Marlin 方法改成 `AutoAWQLinearMethod`。共发生 112 次，对应 28 层各自融合后的 QKV、注意力输出、门控与上投影、下投影。它保留普通 AWQ 格式。这个实验没有改动安装目录，也没有把强制选择伪装成设备不支持时的自动回退。

## 从 255 行到 256 行，何时先反量化再做矩阵乘

[普通实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L893)在调用时还要根据输入行数做一次选择。本次未开批次不变性模式，也未启用 Triton 替代实现。让首层投影分别接收 255 和 256 行，权重不动。

<KernelPath />

[普通路径的设备记录](../../../../../examples/vllm/results/extensions/awq.json)里，255 行先出现四位矩阵乘内核，随后有归约。256 行则先出现 `dequantize_weights`，随后的矩阵乘使用 FP16。投影有 $1024\times4096$ 个权重，后者要临时写出 8 MiB 的完整矩阵。它也获得了使用成熟稠密矩阵乘内核的机会。行数越多，这次还原越有机会由更多输入分摊。

256 是这条实现的启发式阈值。相同两种输入交给默认 Marlin 路径，设备记录里仍是 Marlin。只在源码中搜索到一个阈值，直接把它用来解释默认配置下的耗时变化，会走错分支。

## 回退后还要通过形状检查

另做一个不触碰文件的失败实验。对本机真实的首层对象构造组长 96 的配置。[Marlin 支持的组长](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L32)不含 96，选择结果退到普通方法。但输入宽度 1024 除以 96 还剩 64。[创建参数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/layers/quantization/auto_awq.py#L94)时就报了对齐错误。程序保留了 `bad.method` 和 `bad.error`，没有拿这份配置运行推理。

一项优化不适用时，另一条实现也许能计算相同格式。若那份格式连如何覆盖当前分区都没定义，换一种矩阵乘内核本身解决不了问题。
