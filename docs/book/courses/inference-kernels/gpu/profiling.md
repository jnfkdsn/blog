---
description: 用 PyTorch Profiler 和 Nsight Systems 区分主机提交、同步等待与内核执行，沿关联号检查工作间隙，再关闭采集验证优化。
keywords: GPU Profiling、PyTorch Profiler、Nsight Systems、NVTX、CUDA Runtime、Correlation ID
updated: 2026-12-26
pageClass: compact-tables
---

<script setup>
import Submission from './Submission.vue'
</script>

# 用 PyTorch Profiler 与 Nsight Systems 分析内核提交间隙

把 16 次行归约从 Python 循环移进 C++，GPU 仍然执行 16 次同样的内核。从开始提交这 16 次计算，到最后一次流同步返回，整组工作的墙钟时间中位数从 268 微秒降到 153 微秒。这是关闭采集器后测得的结果。省下的时间在哪里？

计时告诉我们变化有多大。性能剖析（profiling）保留更多信息，帮助我们解释变化。对于这个问题，第一份有用的材料是一张**时间线**。它能同时展示主机何时提交工作、GPU 何时执行，以及主机在哪一步等结果。等定位到内核里面的问题，再用 [Nsight Compute](./counters.md) 观察执行指令和访存。

## 两个循环发出相同的 GPU 工作

[实验程序](../../../../../examples/inference-kernels/submit.py)用第 2 章的一束版计算八个行和，每行都读满 256 项。Python 循环和 C++ 循环都在同一条流上，输出反复写到同一位置，只在最后同步一次。

```python
# Python 循环
for _ in range(16):
    native.call(1, x, n, out)

# C++ 循环
native.call(1, x, n, out, repeat=16)
```

两段代码是两次独立试验。[Python 接口](../../../../../examples/inference-kernels/runner.py)每次都要确认张量的类型、形状和设备，取几个指针，再经 `ctypes` 进入[共享库](../../../../../examples/inference-kernels/rows.cu)。第二种写法只经过一次这条路径。进入 C++ 以后，循环里的每次迭代仍逐次调用 CUDA。它没有做算子融合，也没有让一条 GPU 指令完成原来的 16 份计算。

如果主要时间花在设备计算上，两条路径的差异可能很小。如果每个内核很短，主机迟迟不能提交下一项，程序在两次内核之间就可能花掉比计算更多的时间。要区分它们，可以把同一条流上第一项开始到最后一项结束的跨度写成

$$
T_{\rm span}=
\underbrace{\sum_{i=1}^{16}(e_i-s_i)}_{\text{目标内核执行时间}}
+\underbrace{\sum_{i=2}^{16}(s_i-e_{i-1})}_{\text{相邻内核之间的间隔}}.
$$

这里 $s_i,e_i$ 是第 $i$ 个**设备内核**的起止时刻。第一项开始前的准备和最后一项结束后的返回都在这段跨度之外。若内核分布在几条流上，需先处理[区间重叠](./timing.md)，上述分解只适用于这里的顺序执行。

## 捕获一段能还原调用关系的轨迹

采集前先预热，两条路径各运行四轮，避免把首次载入算进来。在 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) 里同时打开 CPU 与 CUDA 活动，用 `record_function` 给两段工作命名。标记覆盖提交和最后的流同步，输入准备和正确性检查放在外面。GPU 内核通过 CUDA 活动记录关联到启动它的主机调用。

```python
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as p:
    for mode in ('python', 'cpp'):
        prepare()
        with torch.profiler.record_function(mode):
            submit(mode)
            stream.synchronize()
        assert torch.equal(out, ref)
p.export_chrome_trace('runs/submit.json')
```

读者工程的 `python3 submit.py kineto` 生成完整轨迹。用 `python3 read_submit.py runs/submit.json` 可以取出两段轨迹中的配对事件。直接运行 `python3 read_submit.py` 则读取[这里的样本](../../../../../examples/inference-kernels/results/submission.json)。两段分别以标记开始为零点，保留原时间差，单位为纳秒。图内统一换成微秒。

<Submission />

在 PyTorch 轨迹中选 Python 循环的第二次启动。主机从 180.203 到 193.461 微秒执行 `cudaLaunchKernel`。关联号 21 把它连到从 232.923 微秒开始的设备内核。前一个内核在 199.832 微秒完成，两次设备工作之间有 33.091 微秒。这段间隔可以直接在 GPU 轨道上量出来。

**上下两条轨道的矩形看起来对齐，精度却有限。** 按图上的位置，第二次启动调用似乎在前一个内核结束前 6.371 微秒就已返回。可把滑块移到第 16 次，流同步调用记录在 427.136 微秒结束，最后一个设备事件却到 428.682 微秒才结束。两条轨道的时间戳出现了与同步语义不符的先后次序。

设想把整条 GPU 轨道向左平移 10 微秒。第一个内核的结束就从 199.832 移到 189.832 微秒，和第二次主机调用返回的先后关系颠倒了。这里的 10 微秒只是用来检验判断是否依赖时钟对齐。关联号仍是 21，两个内核之间也仍然相隔 33.091 微秒。要把这段间隔归因于 Python 提交、驱动、其他工作或采集干扰，仅靠图上的距离还不够。

对“主机提交更紧凑”这个判断，可以把证据限定在主机轨道上。量出从首次进入到最后一次退出 `cudaLaunchKernel` 的跨度，再减去 16 次调用内部的用时，余下的就是调用之间 15 段间隔的总和。Python 循环为 $302.291-144.081=158.210$ 微秒，C++ 循环为 $95.632-93.414=2.218$ 微秒。移走重复的接口调用后，主机更快地把下一项工作交给了 CUDA。即使不知道两条轨道之间该平移多少，这个判断也成立。

## 用 Nsight Systems 看主机在等什么

当疑问涉及应用线程、CUDA API、拷贝和多条流的关系时，可以在进程外启动 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。这次用 NVTX 标记同样的两段主机代码。关闭 CPU 采样和上下文切换采集，先把视野限定到 CUDA 与应用标记。

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o runs/submit python3 submit.py trace
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum runs/submit.nsys-rep
```

在报告里先找到名为 `python` 和 `cpp` 的 NVTX 区间，展开应用线程的 CUDA API，再展开 GPU 的上下文和流。点击一次启动，沿关联关系定位设备内核。两边分别应当有 16 次启动和 16 次对应的行归约。同步调用与它在等的设备计算常常重叠，把二者相加会重复计算。按函数汇总的统计表能检查调用次数，却丢掉了先后关系。

在这台 WSL 上，Nsight Systems 2023.4.4 的报告只录到了主机调用。换用 2026.1.3 后，[设备事件](../../../../../examples/inference-kernels/results/nsys.json)也能读到。全程统计中有 38 次 `cudaLaunchKernel`，只有 32 个内核是我们要找的行归约。其余六个来自填充输出和核对结果。NVTX 区间把这些辅助工作排除在外。若报告缺少 GPU 轨道，仅凭 API 次数无法推算执行间隔。

切到图中的 Nsight Systems，观察斜纹标出的同步调用。Python 段在第 434.617 微秒才发起同步，调用耗时 19.764 微秒。C++ 段在第 149.522 微秒就开始同步，反倒等了 150.958 微秒。**更早交完工作的一方，可以在同步调用里等得更久，同时更早得到结果。** 两段从标记开始到同步调用返回的时间分别是 454.381 与 300.480 微秒。若只按 API 耗时排序，看到一项同步变长就判断优化失败，会得出相反的结论。

`python3 read_nsys.py` 用同一份记录复算。两段设备内核执行时间合计分别为 52.625 和 52.200 微秒，与 PyTorch 独立采集的量级接近。主机上 15 段间隔的总和则从 186.611 降到 3.261 微秒。两次运行的关联号和时钟原点都不同，不能跨报告配对。

## 回到没有采集器的程序

先看 PyTorch 这一次采集内部的分解。

| 提交方式 | 16 个内核合计 | 首尾跨度 | 其中的间隔 |
|---|---:|---:|---:|
| Python 循环 | 51.830 μs | 232.566 μs | 180.736 μs |
| C++ 循环 | 51.252 μs | 187.494 μs | 136.242 μs |

在这份轨迹中，两组设备计算的总时长接近，首尾跨度的变化主要落在间隔上。中间每段空隙各自的成因仍有待查证。Nsight Systems 那一份里，C++ 组最后的设备事件也比同步返回晚了约 21 微秒。因此两份报告都用各自的设备轨道算内核跨度，用主机轨道算等待。

另起进程，运行 `python3 submit.py time`。从进入循环前计到同一次流同步返回，测的是一整组，不含 NVTX、剖析器和输出检查。每轮交替先测哪一种，共 32 对。

| 原始样本 | Python 中位数 | C++ 中位数 | C++ 耗时较短 |
|---|---:|---:|---:|
| [进程一](../../../../../examples/inference-kernels/results/submit1.json) | 267.72 μs | 152.60 μs | 30 / 32 |
| [进程二](../../../../../examples/inference-kernels/results/submit2.json) | 259.66 μs | 160.27 μs | 31 / 32 |

每一对都用 Python 组的时间减去 C++ 组的时间，再取 32 个差值的中位数。两个进程中，每组工作分别节省了 106.10 和 99.37 微秒。直接用两列中位数相减会拆散同一轮里的两次测量，得到的数值也不同。

这里可以采用一次进入库、连续提交的方案。删去的是重复跨语言调用以及随调用发生的检查和准备，内核本体没有改。不能把两列中位数的差称为“Python 解释器耗时”，也不能要求它恰好等于采集时少掉的 44.494 微秒间隔。

真实解码里，下一步如果先要拿到本步采样结果，提前发出十六次相同调用就改变了程序。这个实验能迁移过去的是诊断方法。先确认结果依赖，再定位临界路径上究竟有多少可提前提交的工作。
