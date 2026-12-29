---
description: 按总行数、解码长度、请求容量和微批数推演 Model Runner V2 的分派顺序。
keywords: vLLM、CudaGraphManager、FULL、PIECEWISE、NONE
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Compatibility from './Compatibility.vue'
</script>

# FULL、PIECEWISE 与 NONE 的候选查找和兼容条件

配置中的 `FULL_AND_PIECEWISE` 可以理解为引擎准备了两种不同范围的录制方式。真正交给某个批次的执行模式只有一种。用第 20 章的主干说明它们的边界。

| 模式 | CPU 在主干入口做什么 | 本例的注意力 |
| --- | --- | --- |
| FULL | 提交已录好的主干 | GPU 工作包含在同一次重放内 |
| PIECEWISE | 沿父图执行，分别重放可捕获区间 | 单独执行并衔接前后区间 |
| NONE | 本次不重放，直接调用主干 | 当前路径正常执行 |

FULL 仍允许主干之前准备输入、之后另算分数。NONE 也能调用已经编译好的普通段。若模型从启动时就完全关闭编译，情况当然不同。对照[官方设计](https://docs.vllm.ai/en/latest/design/cuda_graphs/)时，还需确认所读的是哪一版运行器。

## 从预先填好的表里取候选

[建表时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L285-L425)，普通的提示规格按总行数排列。若相邻两档为 32 和 64，33 到 64 的查询都预先关联到 64。全图和分段候选分模式填入，同一档还可能有其他限制不同的描述。服务阶段没有必要每次排序，也不会在一个候选被拒绝后无条件枚举所有更大的尺寸。

统一解码还有另一张表。先用每请求长度 $q$、有效的活跃 LoRA 数和微批数找到组，再用 $n=\lceil N/q\rceil$ 查可容纳的请求数。普通单卡等长解码时 $N=bq$，所以 $n=b$。若外层并行协议扩大了本地要覆盖的行数，这两个数可以不同。三条各一行的解码在本次请求规格 `[1,2,4]` 中查到四条容量。

[分派过程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L557-L602)把找到的解码候选放到按总行数得到的列表前面，再依次检查兼容性，返回第一个通过者。在没有统一长度时，直接从按行数取得的候选开始。

## 形状能装下，仍有可能不能运行

把问题缩到两个候选。它们都有八行，前一个 FULL 图最多容纳四条请求，最长查询不能超过三。后一个 PIECEWISE 图没有这两项限制。修改批次条件，[程序](../../../../../examples/vllm/compile/boundaries.py)把这组描述交给固定版的分派函数。

<Compatibility />

[兼容判断](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L111-L139)有三种比较。行数与有限的请求容量只要覆盖实际需求即可。统一查询长度若有限制则要相等，微批数与有效 LoRA 数也要相等。若图限制最长查询，调用者还必须能给出一个足够小的已知上界。长度未知并不能证明安全。两个微批即使合计仍为八行，也无法直接用一次微批的执行结构代替。

[五条返回记录](../../../../../examples/vllm/results/compile/boundaries.json)最后一条为 NONE。此前两项都没有被选中，代码构造一个保留实际行数与请求数的描述，交回运行器。这里没有发生编译异常。

## 分派结果要在使用处确认

多卡路径还会[同步数据并行各方的决定](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/dp_utils.py#L181-L218)，协调工作量和图模式。本专题的设备记录只有单卡。沿着[运行器的实际分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2241-L2289)读，FULL 与 PIECEWISE 最终都调用 `replay()`，持有图的对象却不同。

**FULL 由运行器的图管理器持有。** `ModelCudaGraphManager` 传入整份执行描述，查 [`graphs[desc]`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L603-L617)，对选中的主干图调用一次 `replay()`。在服务这一批时，Python 不需要逐层走进主干。

**常规 PIECEWISE 由各普通段的包装器分别持有。** 运行器另建一个更小的 [`BatchDescriptor`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/forward_context.py#L30-L52)，本次只填补齐后的行数和有效 LoRA 数。把它和模式放进前向上下文后，[`run_pw_graph`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L629-L635)仍会调用 `model(**model_inputs)`。父图依次走到各段，每个包装器[从上下文取出这个键](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L235-L267)，在自己的 `concrete_cudagraph_entries` 查找并[重放](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L356-L371)。A 与 B 同在首批，29 段拿到的键都是 64 行、零个活跃 LoRA。各段分别查表，所以会出现 29 次重放。

对于 NONE 或与包装器不匹配的模式，包装器直接调用下面的程序。这条分支在[录制 FULL 图](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L511-L536)时也很重要。[捕获前向](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L849-L875)把模式设为 FULL，分段包装器就不会再把自己的 PIECEWISE 重放嵌进去。外层可以在一次捕获里收进普通段和注意力的工作。

[下一节固定同样的 33 行](./padding.md)，只改可选图的行数。这样能观察到候选表里选中的容量怎样传到实际计算中。
