---
description: 对同一停止条件做四组设备采集，从 CUDA 复制和流等待记录判断一次主机决策发生在哪里。
keywords: 图中断、主机同步、设备回传、D2H、Nsight Systems、CUDA、torch.cond、graph_break
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import SyncGrid from './SyncGrid.vue'
</script>

# 断图和 GPU 同步可以分别发生

在两段独立的 GPU 操作之间执行一条 Python 语句，只要它不需要设备刚算出的值，主机就可能直接继续提交工作。同样，一张完整的 FX 图也可能调用一个需要主机决定下一步做什么的实现。

要区分这两件事，可以同时记录两条线索。Dynamo 在哪里停止捕获，运行时又在哪里把设备数据取回主机。

## 给同一份计算加一个没有读取的断点

[设备实验](../../../../../examples/inference-optimization/capture/sync.py)使用四个版本。第一种保留 `item()` 和 Python 判断，最后两种使用上一节的 `where`、`cond`。还需要一个对照，强制捕获中断，但不让主机读任何词元。

```python
token = scores.argmax(-1)
new = count + 1
torch._dynamo.graph_break()
limit = torch.where(token == 11, torch.zeros_like(new), new + 1)
```

这段代码把两个张量直接传给后续程序。Python 可以持有张量对象，读取它的形状，甚至把它作为另一段设备计算的输入。只要使用同一条流，后续操作就能排在生产者之后。主机不需要先知道 `token` 是 7 还是 11。

## 从主机提交找回设备复制

每个版本都先运行继续与停止两条输入，再在同一进程中对相同输入各采一次。四个版本使用同一个后端实现，直接执行收到的图模块。正式区间内没有再次交付新图。每个区间外才检查输出，避免把检查本身的主机读取算进去。

<SyncGrid />

以第一条输入为例，在[导出记录](../../../../../examples/inference-optimization/results/capture/transfers.json)里找到 `step0`。关联号 87 的 `cudaMemcpyAsync` 对应 8 字节的设备到主机复制。紧接着 88 是 `cudaStreamSynchronize`。`argmax` 得到 int64 编号，主机要用完整的整数作判断。复制名字里有 Async，取整数的 Python 操作仍要等到这个值可用。

显式断开的 `gap0` 调用了两个后端对象，却没有找到回传和对应的流同步。它和一次完整捕获的 `on_tensor0` 都记录到 6 个内核。多了一次交接，张量计算仍然可以按原来的队列顺序提交。

## 完整捕获的 cond 为什么只回传一字节

`control0` 只执行了一个顶层图对象。关联号 491 复制了 1 字节，492 又出现流同步。区别在于图中先完成了 `token == 11`，传回的是一个布尔值。

本例使用直接运行 FX 的后端。在 [PyTorch 2.9 的普通稠密实现](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_higher_order_ops/cond.py#L303-L312)中，`cond_op_dense` 仍通过 `if pred` 选择分支。对 CUDA 上的标量谓词作 Python 真值判断，主机需要知道这一个比特的答案。此次实现用一字节传递它。若换由另一后端降低控制流，必须重新检查。

这一组可给出两个独立的反例。

- 从 `where` 改成显式分两段，顶层执行次数从 1 变成 2。没有因此出现结果回传。
- 从完整的 `where` 改成完整的 `cond`，顶层执行次数仍为 1。出现了读谓词的回传和等待。

## 这份时间线能支持怎样的优化决定

传回 1 字节与 8 字节对主机有相同的一项约束，必须等到生产它的工作完成。想把 CPU 的后续工作提前，就要找出下一项真正依赖这个决定的操作。若只是准备另一条独立请求的输入，可以先做。若要复用刚刚结束的请求所占的页，停止判断与旧页最后一次访问都需要满足。

运行 `python3 capture/report.py 5` 可把[图对象调用](../../../../../examples/inference-optimization/results/capture/warm.json)与复制和等待并列查看。[提取程序](../../../../../examples/inference-optimization/capture/unpack.py)按 NVTX 范围内提交的 CUDA API 关联设备活动，最后统一等待的调用在这些范围之外。没有发现回传只限于这些被记录的调用。本实验刻意保留很小的输入，不能据此给四种写法排速度名次。
