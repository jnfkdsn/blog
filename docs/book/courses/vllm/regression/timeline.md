---
description: 借助 PyTorch Profiler 的关联编号重建提交、采样、拷贝和确认。分辨显式等待、延后取结果和批内共享工作。
keywords: vLLM、PyTorch Profiler、关键路径、首项延迟、异步调度
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import TimelineRows from './TimelineRows.vue'
</script>

# 从 GPU 工作追到主机确认，定位首项为什么返回得晚

A、B 合批时，B 只要一个 token。它的结果已经复制到主机，执行引擎却继续为 A 提交第二次前向。此时 B 的用户还在等，分析器里负责等结果的函数却只占了几十微秒。若按函数耗时从大到小找「等待」，很容易漏掉这段时间。

## 一次输出的两项前提

先看[带批次队列的执行循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L761-L855)。首批可以先入队，第二次进入循环时优先提交下一批。要把首批变成一次对外返回，设备侧必须产生结果并完成必要的复制，主机也必须执行到取出这份结果的地方。[异步输出对象](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L175-L219)在读取时同步复制事件。

设主机走到等待点的时刻为 \(H\)，结果可读的时刻为 \(D\)。如果暂时略去队列管理和回调，最早可取出结果的时刻是 \(\max(H,D)\)。主机阻塞时间是 \(\max(0,D-H)\)。当主机更晚才来取结果，阻塞时间趋近零，用户等待却可能增加。

本次跟踪从进程内 `step` 开始，两条请求已经进入引擎，预热已完成，也没有 HTTP 消息传输。它可以定位引擎内部的延迟，无法把线上请求到达之前的差额归给其中某个算子。

## 用提交关联号重建时间线

[采集程序](../../../../../examples/vllm/regression/measure.py)用 PyTorch Profiler 标记调度、执行、采样、取输出、更新和外层 `step`。主机调用在时刻 \(t\) 返回，只表示调用结束，未必表示设备已经执行完它提交的所有工作。若把每个内核都算给同一时刻正在执行的主机函数，首批前向就可能被算进第二轮调度。

[解析程序](../../../../../examples/vllm/regression/timeline.py)读取 Chrome trace，给同一主机线程上的 CUDA 提交标注最内层调用，再按 `correlation` 把设备活动连回提交者。图的一次启动可以对应很多内核。单独保留 kernel、复制与清零活动，排除覆盖这些工作的 GPU 注释区间。求活动总长时，重叠区间只计一次。图中条形画的是起止范围，范围中间仍可能有空隙。

<TimelineRows />

## 首批已算完，第二次提交仍然挡住返回

[同步即时](../../../../../examples/vllm/results/regression/timeline-se.json)在 26.70 ms 开始更新首批，26.97 ms 才进入第二批执行。[异步即时](../../../../../examples/vllm/results/regression/timeline-ae.json)在 30.53 ms 开始提交第二批，直到 52.28 ms 才从这次调用返回。首批采样相关的设备活动，包括复制，在 32.47 ms 已经结束。主机却到 52.96 ms 才进入第一次 `_wait_for_output`。等待函数本身只用了约 0.03 ms。到 53.00 ms 开始确认首批时，第二批前向的设备活动已经结束，第二次采样相关的设备工作还在进行。

这里能观察到约 20 ms 的间隔。采样组的最后一个设备活动只能作为该组完成的观测边界，并非精确的事件就绪时刻。更重要的是，跟踪会放大大量细小的主机调用。这段间隔说明首项可以怎样被推迟，不能从[未插桩的 28.76 ms](./timing.md)里直接扣掉 20 ms。

## 缩短提交之后，等待函数反而更长

[AG](../../../../../examples/vllm/results/regression/timeline-ag.json) 的第二批用整图。主机在 15.51 ms 就从第二次执行调用返回，16.22 ms 进入等待，25.39 ms 离开。此时第一次采样相关设备活动直到 25.37 ms 才结束。与 AE 相比，主机更早来取结果，显式等待反而增长。这组数据不支持以缩短等待函数自身耗时为目标。

再比较 AG 与 [Guard](../../../../../examples/vllm/results/regression/timeline-guard.json)。两轮合计的 `cudaGraphLaunch` 从 30 次减到 1 次，运行时接口 `cudaLaunchKernel` 从 70 次增到 209 次。直接调用驱动接口的提交另计。首批前向对应的 GPU 内核数只从 322 变成 321。取消 29 次图重放并没有消去这些图承载的大多数工作。

首批主干的投影算子一次处理 A 和 B 的输入，B 的完成依赖这一次计算，A 的下一次前向也依赖它。两条请求的延迟都包含这段时间，统计设备工作时却只能记一份。如果要判断 B 离开后能省多少时间，需要另跑 A 单独在场的批次，连图规格都可能改变。

还有一种延迟甚至发生在请求第一次前向之前。下一次给设备提交四条长提示，其中一条要等到第一条请求完成才能入场。先看[可供调度的 KV 页数](./capacity.md)是怎么决定的。
