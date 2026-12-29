---
description: 区分可以变化的维度、决定计算路径的条件和主动分图，复查 vLLM 对默认守卫的处理。
keywords: vLLM、符号形状、guard、mark_dynamic、fullgraph、graph break
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Guards from './Guards.vue'
</script>

# 动态行数、TorchDynamo 守卫与整图捕获

读 [Qwen3 的装饰器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L306-L316)能看到 `input_ids` 的第 0 维和 `positions` 的最后一维被指定为动态。在 [vLLM 创建编译函数的地方](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/wrapper.py#L129-L166)，却又看到了 `dynamic=False`。到底哪一个行数会写进程序？

## 用一个符号推过一层

把进入主干的行数记为 $T$。在这里，两个一维输入都按这批行排列。位置的**值**可能是 `0,1,…,15,0,1,…`，而位置向量的**长度**仍和编号向量相同。查表只改变每个位置所携带的信息量。QKV 联合投影的权重形状由模型决定，与本轮恰好有多少行无关。

| 操作 | 结果形状 | 需要保持的关系 |
|---|---|---|
| 按编号取嵌入 | $[T,2048]$ | 每项取一行 |
| 联合投影 | $[T,4096]$ | 每行乘同一个权重 |
| 拆出 Q | $[T,2048]$ | 沿特征维取前 2048 列 |
| 按头查看 Q | $[T,16,128]$ | $16\times128=2048$ |
| 整理注意力输出 | $[T,2048]$ | 每行合并 16 个查询头 |

使用符号的价值在于可以保留这些关系。若只记“维度未知”，编译器无法仅凭两份未知长度的向量就断言它们可以逐行配对。读[实际输入和首层视图](../../../../../examples/vllm/results/compile/backbone.txt)时，沿 `s72` 找到同一个符号出现的位置。这个名字是本次跟踪分配的，72 与实际的 64 行都无需写进表中的等式。

装饰器在首次调用前[绑定实参、规范化负轴并逐项标记](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L449-L506)。本次使用 `BACKED`，走 `mark_dynamic` 分支。`dynamic=False` 关闭普遍的自动动态化，显式标出的轴仍然可以进入符号推导。是否真的保留下来，还需要看计算有没有迫使这个维度取特定值。一个依赖行数的 Python 分支就可能缩窄适用范围。

## 为什么图能接受七行，却不能随意换一个开关

考虑一个更小的函数，参数 `sign` 是 Python 布尔值。

```python
def f(x, sign):
    if sign:
        return x + 1
    return x - 1
```

第一次给四行和 `True`，跟踪沿加法分支走完。加法本身能处理七行，因此把行数标成动态很有用。可即使仍给四行，换成 `False` 就必须执行减法。**守卫**是选择已有程序时要检查的前提。它能表达张量的条件，也能约束参与路径选择的 Python 对象。

[受控实验](../../../../../examples/vllm/compile/boundaries.py)用普通 `torch.compile`，后端只记录接到几张图并返回原图的前向。它没有调用 vLLM 的守卫过滤器。四次调用的[观测](../../../../../examples/vllm/results/compile/boundaries.json)如下。

<Guards />

最后一次调用重新用到加法图。累计两次后端调用足以服务四次输入。要把这条经验带到 vLLM，需要先看引擎保留了哪些检查。

在本次非 STOCK 模式，`evaluate_guards=False`。[包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/wrapper.py#L133-L165)配置 `skip_all_guards_unsafe`。从磁盘装入 AOT 函数时，[装载路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L309-L320)也会关闭守卫检查。若启用这版包装器的可选检查，过滤逻辑针对形状环境，也受字节码钩子和动态形状模式的限制。不能把它当成普通 PyTorch 的全部运行时保护。

引擎承担了原本不能省略的判断。模型结构、单卡布局和可选输入的用法在这个实例中已确定。会不断变化的页表、行边界等通过运行时数据送入。若自行在模型里添加 `if T > 32`，却只让编译器见过较大的那一路，图上存在一个符号 $T$ 并不足以证明较小的输入会走对分支。要让两种路径都能被选择，应将选择移到编译范围之外，分别管理两个程序，或用编译系统能正确表示的条件运算，并分别验证。

## 整图要求在哪里结束

再写一个先加一、再乘二的小函数，故意在两步之间插入 `torch._dynamo.graph_break()`，用 `fullgraph=True` 运行。[同一程序](../../../../../examples/vllm/results/compile/boundaries.json)得到 `Unsupported`。Dynamo 在交出要求的完整图之前就中断了。

vLLM 的[这次冷编译](../../../../../examples/vllm/results/compile/cold.json)却同时记有一张图和 57 个分段。两条记录可以同时成立。先由 Dynamo 将选定的前向完整交给后端，再由 `VllmBackend` 对这份已经拿到的图[安排切分](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L1134-L1148)。前者解决能否完整表示，后者决定每段怎样实现。下一篇看一种保持前向完整的办法，[把依赖运行时状态的操作表示成一个节点](./context.md)。
