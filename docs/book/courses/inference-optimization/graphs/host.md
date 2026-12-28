---
description: 从一次捕获失败追到真实 Qwen3 前向，辨认预热、静态输入刷新、标量同步和图外控制流。
keywords: torch.cuda.graph、捕获安全、item、静态输入、异步复制、流捕获失效、预热、Qwen3
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Refresh from './Refresh.vue'
</script>

# PyTorch 捕获边界内哪些操作能在下一轮生效

`with torch.cuda.graph(g)` 包围的是一段 Python 代码。执行这段代码时，主机仍然在创建对象、选择分支、调用库函数。调用 `g.replay()` 时，主机不会自动再跑一遍这段 Python。这个区别给程序带来两种完全不同的风险。需要当场等设备返回结果的操作会使捕获失败。只依赖主机值的分支却可能顺利捕获，直到下一批才暴露出选错路径。

## 等待一个尚未执行的最大值

[最小实验](../../../../../examples/inference-optimization/graphs/unsafe.py)先在一条非默认流上算 `x.max().item()`，得到 11。预热后再开始流捕获，重复同一行。

- `x.max()` 可以留下计算最大值的设备操作。
- `.item()` 要把这个结果交给主机。第一次使用结果的地方已经在图外，捕获又还没有结束。此时设备不会执行刚记录的节点来满足这次读回。

在[本次记录](../../../../../examples/inference-optimization/results/graphs/unsafe.json)里，读回报 `operation not permitted when stream is capturing`。随后结束捕获，又得到一次错误，说明前面的操作已经使捕获失效。第二条消息是后果。定位时从第一次不允许的操作入手。这个实验单独起进程，结束捕获后不拿失败的图继续测试。

[第 5 章](../capture/sync.md)讨论过把标量放进 Dynamo 图。即使前端能够描述一次取值，也不表示随后的主机等待符合流捕获规则。要在每次重放时重新决定是否停止，可以把判断和两种结果都留在可捕获的设备程序里。若还要让主机据此接纳下一批请求，就在合适的输出边界交付这个结果。

## 预热、捕获和正式输入

回到[第 4 章的词表投影](../capture/backend.md)。四行隐藏向量按取行表选出两行，通过末层 RMSNorm，再乘词表权重。已有的两次普通前向给出了正确的取行表和完整分数。现在把这段单独捕获。

```python
# 省略模型准备。先让工作流等到权重和输入可用。
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s), torch.no_grad():
    x, take = hidden.clone(), indices.clone()
    for _ in range(3):
        head(x, take)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out = head(x, take)

    x.copy_(next_hidden)
    take.copy_(next_indices)
    g.replay()
    snapshot = out.clone()
torch.cuda.current_stream().wait_stream(s)
```

第一次调用库可能初始化句柄、选算法或触发即时编译。[PyTorch 的捕获要求](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs)让我们先在另一条流预热。例子用了三次，重点是进入捕获时这条路径的首次准备已经完成。若预热走了别的分支，就没有覆盖将要使用的操作。实际程序还要持有外部输入和参数，并处理跨流分配寿命。这里假定外部张量在工作结束前始终存活。

`copy_`、重放和快照都在同一条流上。主机无须在每个操作后等一次。若输入由别的流稍后产生，还需要在读取它之前建立相应的依赖。一次在开头的等待只覆盖当时已经提交的工作。

## 更新隐藏向量，漏掉取行表

第一轮顺序 A、B，取行表是 `[0,3]`。第二轮保留[教学执行器原来的 C、A 顺序](../entry/sample.md)，应取 `[2,3]`。两份输入的形状、步长和类型都相同。用[采集的真实隐藏向量](../../../../../examples/inference-optimization/graphs/modes.py)在同一实例上依次刷新。

<Refresh />

只更新隐藏向量时，第一项从 C 的第一行预测下一个词元，最高分编号为 25。改取 C 的最后一行，才得到 882。第二项两次都从行 3 取出 A 的隐藏向量，所以整行分数完全一致。只看 A 又会错过问题。这里比较的是最高分，第一轮 B 的最高分 26081 与它采样交付的 12095 也应区分。

输入缓冲的要求由实际读取决定。只要图通过固定地址读取 `take`，同形状的新表就可以原地写入。如果捕获时 Python 已根据某个开关决定是否做缩放，以后只改开关，节点列表不会因此多出一次乘法。决定要放在哪一侧，正是下一章选择整图或分段执行的起点。
