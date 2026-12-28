---
description: 固定残差归一化的捕获图，分别改变编译区间和 CUDA Graph 的提交边界，辨别三种分段。
keywords: 分图、图分区、图分割、图切分、Graph Partitioning、graph break、FX、split_module、vLLM、CUDA Graph
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Boundaries from './Boundaries.vue'
</script>

# 一次推理有几张图？从前端断图到后端分区和设备重放

一份推理日志里，前端交付了一张图，编译器生成了两段程序，运行时每轮提交一次图重放。三条记录可以同时成立。要看懂这样的日志，首先要知道每个边界两侧谁在交换什么。

[第 5 章的停止判断](../capture/breaks.md)在 Python 中读取了一个设备标量。前端先把能执行的部分交出去，保存尚有用的局部变量和栈上的值。后面执行哪段代码，要等 Python 看见这个标量。这里的切口关系到**原程序怎样继续执行**。

即使消除了所有这样的中断，仍然有理由切分。比如一层注意力前后是很规则的投影和归一化，注意力本身需要按本轮页表选择实现。有的引擎希望把前后两段分别交给编译器，保留中间的一次库调用。有的引擎愿意把整段程序编完，到记录设备工作时再决定哪些调用一起重放。两种选择会限制不同的优化。

## 在完全相同的 FX 图里指定一个切口

取一个解码器中常见的计算。把本层输出 `x` 加回残差流 `skip`，再按行做 RMSNorm。为看清临时值的去向，先只返回归一化结果。

```python
def residual(x, skip, gain):
    r = x.float() + skip.float()
    inv = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
    return (r * inv * gain).bfloat16()
```

两份 BF16 输入各有 32 行，行宽 2048。增益 `gain` 是一行共享的 FP32 权重。程序只含张量运算，`torch.compile(fullgraph=True)` 可以完整捕获。在[切分实验](../../../../../examples/inference-optimization/partition/cuts.py)中，两个后端收到的 `gm.code` 逐字相同。第一种直接编译，第二种先给 FX 节点分组，在算出 `r` 后切开。

```python
# 从 split_module 生成的外层 forward 摘出调用关系
r = self.submod_0(x, skip)
y = self.submod_1(r, gain)
return (y,)
```

编译器分别处理两个子模块。外层函数负责调用次序，第二段接收第一段返回的张量和原有的增益。子模块首次收到实际输入时才编译。这里既没有回到原 Python 函数中途决定分支，也没有发生新的前端捕获。

这个切口的第一项代价已经可以算出。两段约定用普通的连续 FP32 张量传递 `r`，第一段结束时要有 $32\times2048\times4=262144$ 字节可供第二段读取。即使分配器能立刻复用旧缓冲，这 256 KiB 的**中间结果**也得产生。至于整图能不能省掉它，要继续看生成代码。

## 编译好的两段程序可以一起重放

GPU 收到的是内核、复制等工作。CUDA Graph 可以记录一组这样的工作以及它们之间的依赖，以后由主机发起重放。划定记录范围时，编译分区早已确定。

[第二次实验](../../../../../examples/inference-optimization/partition/replay.py)只编译一次切分版。先记录整个外层函数，再把相同的两个已编译子模块分别记录。分开时，后一个图从前一个图写入的固定地址读取 `r`，两个图在同一条流上依次提交。把 `x` 原位取负，用 NaN 覆盖输出再重放，两种结果都与新输入的普通编译执行逐项相等。

<Boundaries />

整图与切分版的内核数来自[普通调用记录](../../../../../examples/inference-optimization/results/partition/cuts.json)。两种重放方式的提交次数来自另一次采集的 [CUDA API 事件](../../../../../examples/inference-optimization/results/partition/replay.json)。合成一次 `cudaGraphLaunch` 后，设备仍然执行两个内核，连接它们的 FP32 张量也仍在。把两个内核融合成一个，需要更早改变编译器能一起处理的范围。

## vLLM 在哪里决定分区

在 [vLLM 0.11.2 的 VllmBackend](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/backends.py#L651-L680) 里，先查 `use_inductor_graph_partition`。启用时，传给 FX 切分器的操作列表为空，分区交由下层处理。否则，才沿着配置里的 `splitting_ops` 追下去。

[split_graph](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/compilation/backends.py#L306-L345) 按图中次序分配子图号。命中的操作单独成组，下一段从新号开始。若一个操作返回元组，而后面只用其中的一个张量，从非占位符结果取元素的 `getitem` 随生产者留在同组。这样跨段接口可以只传用到的分量。外层再构造 `submod_names_to_compile` 时排除命中切分操作的子图。若注意力因命中 `splitting_ops` 被单独切出，就会沿原有调用执行，前后的子图另交编译器。这里分组同时决定了**哪些值能留在段内，哪些调用由原实现接管**。

还有一行格外重要，调用 `split_module` 时要求 `keep_original_order=True`。如果分区器只看谁使用了谁的返回值，一次返回空值的 KV 写入完全可能被排在读取之后。[下一节](./dependence.md)就从这个遗漏出发，确定切分后必须保留的顺序。

在读者工程根目录运行 `python3 partition/report.py 8 --code` 可对照捕获图、外层程序与设备事件。文中的 vLLM 分组规则来自上述版本的源码，实验使用能逐行检查的独立后端。
