---
description: 追踪 Inductor 的矩阵乘法候选生成、设备筛选和调优记录，分辨没有入选与实测落败。
keywords: TorchInductor、GEMM、模板、ATen、自动调优、Autotuning、实现选择
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Choices from './Choices.vue'
</script>

# 一次矩阵投影为什么交给外部库

[第 4 章的词表投影](../capture/backend.md)最后调用了 `extern_kernels.mm`。这个名字告诉我们，包装程序把矩阵乘法交给已有的实现。它没有告诉我们编译器试过几个备选，也没有告诉我们是哪一个 CUDA 内核执行了乘法。

本章把这两个问题分开。先看编译器构造实现集合、选定一种调用方式的过程。随后固定生成程序，观察同一个调用在运行时怎样随输入换核。

## 选择器实际收到了什么

为了能同时检查模板、库实现和数值，把投影缩到一个有固定大小的实验。输入 $X$ 有 128 行，行宽 2048，权重 $W$ 有 1536 行，计算 $Y=XW^\mathsf{T}$，输入和输出都是 BF16。这里用随机矩阵重新编译。这次观察不能倒推前面大词表的候选名单。

[choices.py](../../../../../examples/inference-optimization/partition/choices.py) 设置 `max_autotune_gemm=True`，允许使用 ATen 和 Triton 两类实现。在 `mm` 调用 `autotune_select_algorithm` 之前把传入的候选记下来。第一次记录只有一项。

```text
ExternKernelCaller   mm
```

使用外部调用的理由到这里已经明确了一半。[选择器入口](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/select_algorithm.py#L2417-L2440)遇到这个唯一候选，可以直接生成输出节点。源码中也保留了一类例外，某些 CUDA 模板即使只有一个，还得经过调优流程获取工作区大小。因此“打开调优”“枚举出多个候选”“实际计时”需要分别查证。

## 模板在哪一步被排除

从 [mm 的候选构造](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/kernel/mm.py#L748-L789) 沿条件往回走。ATen 可用时先加入库候选。非空矩阵还要通过 `use_triton_template` 等判断才可能添加模板。在这条 GPU 路径中，[设备类型、结果类型和 is_big_gpu](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/utils.py#L1612-L1668) 共同参与判断。

本机 RTX 4060 Laptop 有 24 个 SM。这个版本在 [NVIDIA 路径上的阈值](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/utils.py#L1538-L1564) 是 68。于是在本实验给定配置下，筛选已经把这类模板排除。这里用的是编译器的经验条件，不能据此断言这种硬件无法运行对应代码。

[诊断对照](../../../../../examples/inference-optimization/results/partition/choices.json)保持输入、权重和目标硬件不变。每次先重置前端，后两次只在受控调用范围内临时让 `is_big_gpu` 返回真。第三次另外只允许 Triton。实验使用私有接口，不修改安装文件，也不建议把这项改动带进服务。

<Choices />

## 调优日志能解释哪个决定

自动调优（Autotuning）只能在实际送去评测的候选里比较。要解释一条调优记录，先要知道谁有资格参加。

第二次有 16 个候选，其中 15 个为 Triton 模板实例。[日志节选](../../../../../examples/inference-optimization/results/partition/selection.txt)中 `triton_mm_9` 的读数是 0.0424 ms，外部 `mm` 为 0.0587 ms。完整候选名单有 16 项，日志中却只有 10 项计时。这是因为[打印逻辑](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/select_algorithm.py#L3236-L3245)把候选按时间排序，再按[默认显示上限 10](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/config.py#L448-L451)截取。这一次编译最终选中了模板。日志还记录了预编译 2.2186 秒、基准测试 0.6167 秒。每次调用的读数以微秒计，搜索时间却以秒计。少运行几次就换形状时，省下的执行时间可能抵不回这项支出。

这两个读数服务于当时的候选排序。想把其中的差距当作对外性能结论，还需要在新的输入和进程中单独测生成程序，计入上游布局、临时空间、下游消费和复用次数。尤其要避免拿一组带调优的首次编译，和另一组已加载好的程序直接比延迟。

[下一节](./template.md)核对选择的结果。若日志里的模板确实用于执行，应该能从选中参数推算设备实际启动的线程块数。
