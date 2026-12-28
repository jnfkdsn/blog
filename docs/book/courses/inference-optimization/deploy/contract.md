---
description: 通过同一行数符号和一次原地更新，辨认导出图的形状约束、参数、外部状态及调用者责任。
keywords: torch.export、动态形状、图签名、状态写回、推理部署
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import ExportInputs from './ExportInputs.vue'
</script>

# 导出模型的输入约束与状态写回

部署前，构建机上有模型定义、权重和一套能编译它们的工具。部署后，处理请求的进程可能只拿到一个文件。它要能回答三个问题。哪些输入可用，调用后哪些值发生了变化，拒绝这次调用还来不来得及。

[上一章的备用路径](../inflight/fallback.md)留在同一个执行器里，调用双方都知道哪批历史仍然有效。把一段计算搬到另一个进程后，原来隐含在 Python 代码和对象里的约定必须有明确的去处。先看不写历史的输出投影，再导出一个会修改输入的模块，观察更新责任怎样体现在接口里。

## 输出投影的两张输入表必须逐行对应

一批请求经过模型主干，每个需要预测的位置给出一个 2048 维向量。设调用者已经选定相同的 1024 个候选词元，每个候选有一行输出权重。调用者还为每个位置提供一行偏置，可以压低某些候选的分数。

$$
Y=XW^\mathsf{T}+B,\qquad
X\in\mathbb R^{n\times2048},\quad
W\in\mathbb R^{1024\times2048},\quad
B,Y\in\mathbb R^{n\times1024}.
$$

$n$ 数的是要预测的位置。一次请求可能贡献多行，也可能一行都没有。权重由部署包持有。$X$ 和 $B$ 随批次变化，调用者还保留行号到请求、列号到词元的两张映射。张量的形状无法告诉执行器，偏置的第二行有没有误用第一条请求的规则。

[实验输入](../../../../../examples/inference-optimization/deploy/head.py)来自稍后要追踪的[两轮 Qwen3 前向](./requests.md)，每轮各取两个位置。为便于在多条路径上复核，实验抽取共享嵌入矩阵的第 0–1020 行，以及编号 6602、26081、12095 对应的行，将权重和隐藏状态转成 FP32。偏置仅把第 0 列压低 10。**这是缩小了候选集的独立算例**。原引擎预测时仍然计算全部 151936 列。特别地，在 1024 列上归一化得到的概率不能当作原模型的概率。

## 一个维度符号同时约束两个输入

`torch.export` 运行示例并追踪张量计算，形成带签名和约束的 `ExportedProgram`。这里把 $W$ 注册为持久缓冲区。用四行示例导出，约定一次服务 2–8 行。

```python
n = torch.export.Dim("rows", min=2, max=8)
ep = torch.export.export(
    model, (x, b), dynamic_shapes=({0: n}, {0: n}), strict=True
)
```

两个第零维引用同一个符号。只检查各自的区间会漏掉 `(4,3)`。还有更隐蔽的 `(4,1)`，普通加法允许广播，模型会给四个位置加上同一行偏置。这里明确要求一行对一行，即便业务恰好允许共享，调用者也得按约定展开。

<ExportInputs />

[导出与重载记录](../../../../../examples/inference-optimization/results/deploy/aot/build.json)里，约束表给出 `s52: VR[2, 8]`。重载后调用 `ep.module()`，四行配三行触发行数相等检查，九行触发上界检查。两个输入各一行却能运行。

PyTorch 2.9 的[守卫生成代码](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/export/_unlift.py#L563-L579)对重复符号生成等式，对有限上界生成比较，但在这段路径中，**下界大于 2** 才会写入下界比较。于是一次调用成功，既不能扩展导出时声明的范围，也不足以证明另一个后端接受同样的输入。后面直接执行编译包时，[宿主检查](../../../../../examples/inference-optimization/deploy/package.py)先核对两侧行数、固定宽度、FP32、设备和连续步幅。越界样例只测检查器。

## 图的返回值里也可能有写给调用者的新状态

输出投影的[图签名](../../../../../examples/inference-optimization/results/deploy/aot/build.json)把三个图输入分成两类。`b_weight` 是 `BUFFER`，指向模块里的 `weight`。`x` 和 `b` 才是调用者提供的 `USER_INPUT`。前者也出现在图的参数列表中，不能由此推断运行时要上传三份数组。

再看一个有副作用的模块。它在原数组上累加本轮增量，只把每行之和作为普通返回值。

```python
def forward(self, previous, update):
    previous.add_(update)
    return previous.sum(-1)
```

用两行三列全零的旧状态和全一增量导出，调用 `run_decompositions()` 后，图中的核心计算可以写成

```python
new = previous + update
total = new.sum(-1)
return new, total
```

直接执行这个函数式的 `graph_module`，原数组仍全零。输出签名给 `new` 标上 `USER_INPUT_MUTATION target='previous'`。调用 `ep.module()` 时，封装层按签名完成写回，原数组变成全一，用户只收到 `[3,3]`。如果接入自己的执行器，只拿最后一个输出，首轮结果完全正确。第二轮再加一，应该返回 `[6,6]`，丢失写回的版本仍返回 `[3,3]`。

导出图可以交代哪一个输入需要更新。哪些页属于这个请求、取消后要不要发布更新、谁还读着旧页，仍由外部执行器管理。部署时允许把写回放在封装层，也可以把新状态显式交还给调度器。两者需要约定**谁负责完成一次更新**。这正是[导出图](https://docs.pytorch.org/docs/2.9/export.html)和一个可供推理进程调用的完整接口之间的距离。
