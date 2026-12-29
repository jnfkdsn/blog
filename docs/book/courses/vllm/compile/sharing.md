---
description: 从子模块、形状范围、产物内容三者的映射复算去重规模，解释共享程序与逐层执行的关系。
keywords: vLLM、AOTCompiledArtifact、去重、动态范围
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Pieces from './Pieces.vue'
</script>

# 29 个编译区间怎样共用三份程序

[冷启动的记录](../../../../../examples/vllm/results/compile/cold.json)里有三个计数。`num_inductor_compiles` 是 29，`num_compiled_artifacts_saved` 是 3，`num_aot_artifacts_saved` 是 1。第一个沿子模块数编译接口的调用，第二个数实际保存的不同子产物，第三个数整套模型入口产物。

如果只保存了三份程序，怎样找到第 14 层之后应该调用哪一个？

## 一次冷启动中，重复区间在哪里停止编译

要解释上一章为何只看见三次目标 Pass，必须回到写文件之前。沿[独立编译适配器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/compiler_interface.py#L251-L275)读，函数刚进入就会增加编译计数，此时还没有完成图变换。上层的 [CompilerManager](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L289-L345)在这次调用期间临时接管 PyTorch 生成 `autograd_cache_key` 的位置。它开启输入规范化，让结构相同而节点名不同的子图也有机会得到相同的键。键还涉及输入的元信息和编译配置。

若键已在本次编译的 `loaded_artifacts` 里，继续做后面的变换就浪费了。内层用 `StopCompiling` 提前退出。管理器接住这个信号，取出先前的可调用对象交给当前区间。它不表示模型编译失败。

为核实这一点，[另一次冷构建](../../../../../examples/vllm/compile/reuse.py)沿用第 22 章显式头数的设置，在适配器出口记录这个信号并原样抛回，在管理器返回处直接比较对象身份。[记录](../../../../../examples/vllm/results/compile/reuse.json)的 `index` 只数普通段，因此第 $i$ 次入口对应父图段号 $2i$，这里都从 0 编号。

| 普通段序号 | 对应父图段 | 提前退出次数 | 返回对象的编号 |
| --- | --- | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 2 | 0 | 1 |
| 2–27 | 4、6、…、54 | 26 | 1 |
| 28 | 56 | 0 | 2 |

29 次进入，26 次取回已有实现。于是留下三次真正到达目标 Pass 的机会，匹配次数依次为 1、1、0。这个实验测的是编译时的**内存复用**。下面回到未改写的基线，检查保存时另做的一次去重。

## 从父图的调用点查程序

第 14 层注意力在子图 $2\times14+1=29$。随后执行的是 `submod_30`。这次每个普通段只为一个动态范围准备实现，包含 1 到 192 行。[编译索引](../../../../../examples/vllm/results/compile/index.json)的 `cold.pieces` 中，30 对应的摘要以 `7d580765` 开头。再取第 2 段和第 54 段，三个条目指向同一份内容。

<Pieces />

[逐段收集时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L881-L912)，每个调用位置都要有入口，哪怕它们在内存中共享一个对象。[保存器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/caching.py#L64-L139)先对序列化的子产物字节计算摘要。第一张表把“子模块名和范围”映射到摘要，第二张表才按摘要保存字节。相同内容只存一次。改了范围就多出一种可能的入口，是否还能共享要继续比较产物。只数模型层、只数图文件、只比较算子名，都无法重建这个关系。

## 为什么中间 27 段可以执行同一份程序

回到[跨层切分](./split.md)。每个中间段都做上一层的输出投影和前馈，再做到下一层的 QKV 与旋转。形状和实现一致时，线性层的权重可以作为参数传入。第 30 段接到第 14 层的注意力结果和残差。它会用第 14 层的输出与前馈权重，再用第 15 层的输入归一化和投影权重。即使一段程序可以同时服务所有这些位置，拿上一段的计算结果直接代替它仍会算错。

首段多了词嵌入，末段要做末端归一化，它们分别有自己的实现。若一个模型每隔几层换用另一种注意力或不同的投影宽度，中间段也可能分成多类。这里用摘要确认共享，再用模型结构解释原因。

## 一个编译范围怎样覆盖九种设备图

同一个入口可以关联不止一种实现。[PiecewiseBackend](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/piecewise_backend.py#L136-L190)为指定的单个尺寸和各个区间准备条目。调用底层程序时，[选择函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/compilation.py#L1706-L1719)优先找明确指定的单尺寸，再查覆盖当前行数的范围。例如若另外指定 64 行单独编译，64 行可以用专门实现，63 行仍用区间版本。

本次 `compile_sizes=[]`，没有额外指定的单尺寸。九档提示规格是在九个具体行数上用同一个区间程序各录一遍设备工作。重放命中时，图里的设备操作已经确定，不必每次都进 Python [重新选一遍区间](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/piecewise_backend.py#L342-L375)。因此同一份程序可以对应很多次捕获。

## 三种大小分别能回答什么

按[保存时记录的载荷长度](../../../../../examples/vllm/results/compile/index.json)，首尾各占 1,449,324 和 921,460 字节，合计 2,370,784 字节。中间那份占 1,443,939 字节。若每个调用点都独立保存，子产物合计为

$$
\begin{aligned}
 &2\,370\,784\\
 &+27\times1\,443\,939\\
 &=41\,357\,137\ \text{字节}.
\end{aligned}
$$

中间那份只存一次，三份共 3,814,723 字节。整套 `model` 文件实测为 7,958,929 字节。里面还包含恢复调用关系和编译函数所需的其他信息，不能用三份子产物的和代替完整文件大小。目录里的其他 Inductor 文件和模型权重另外计算。

第一个数是重复保存的假设，第二个数衡量子产物实际载荷，第三个数才是这次复制整套入口文件要传送的数据量。它们都不能直接换成显存节约。运行器还要逐段接回参数和设备缓冲。[重新启动一次](./reload.md)，就能看出哪些工作真的被省掉。
