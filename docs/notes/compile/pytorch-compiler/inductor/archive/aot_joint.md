---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 3
title: AOT 与联合图划分
updated: 2026-11-28
---

# AOT 与联合图划分

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

Pre-grad 交出的是一次模型调用的 FX 图。后端接下来需要的是可以分别编译的计算：推理时一张图就够了，训练时前向运行结束后，反向还要拿到求梯度所需的数据。**AOT 在这里决定的是两次计算怎样交接。** 对用户，模型仍按原来的参数和返回值调用。对后端，前向除了交出模型结果，还可以多交出几个反向要用的值。

## 1. 从一次调用到后端编译回调

AOT 先整理输入修改、视图和输出之间的关系，在函数式化和所选算子分解的环境中重新追踪。这样，原地操作产生的新值能用图上的边表达，返回给用户时需要恢复的修改或别名关系则由调用包装处理。这里的 FX 节点多是 ATen 运算。原地加法与调用包装的推演见[函数式化与算子分解](../../04_normalization.md)。

```text
推理图 → 推理编译回调：应用 joint-graph 规则 → post-grad

训练联合图（前向 + 反向）→ joint-graph 规则 → 划分
                                         ├─ 前向图 → 前向编译回调 → post-grad
                                         └─ 反向图 → 反向编译回调 → post-grad
```

在课程版本中，Inductor 的 `partition_fn` 先运行 joint-graph passes，再交给划分器。图上可以预先折叠满足条件的常量、清理冗余运算或匹配子图，划分器据此看到一张整理后的依赖图。推理编译路径也能调用这组图改写，随后直接编译推理图。运行这组规则与是否要生成反向图是两个独立的决定。[训练路径](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2466) · [推理路径](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2674) · [规则执行顺序](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/joint_graph.py#L699)

## 2. 用一条反向依赖决定保存或重算

考虑 `s = sigmoid(x)`、`loss = sum(s)`。若后续传回的标量梯度是 `g`，第 i 个输入的梯度就是 `g · s[i] · (1 − s[i])`。梯度公式已经确定，计算它需要的 `s[i]` 却有两种来源。

| 跨过前反向边界的值 | 反向怎样得到 s | 成本 |
|---|---|---|
| 前向产生的 `s` | 直接读取 | 要把这块中间结果保留到反向 |
| 前向输入 `x` | 再算一次 `sigmoid(x)` | 保留对输入的引用，反向多做一遍 sigmoid |

若调用方原本就持有 `x`，保留它通常只需延长已有存储的使用时间。保存 `s` 则可能让一整块新张量跨越前向和反向。另一方面，重算一次昂贵的矩阵乘和重算一次逐元素函数，代价差别很大。划分器结合依赖、可重算的运算和对保存成本的估计来选跨边界的值。以后 Scheduler 处理的是已经划分好的某一张图，能在这张图内继续融合计算。[保存集合的选择](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L3446) · [默认划分器](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L4109)

## 3. 从两张实图读出划分结果

把下面程序保存为 `train_graph.py`，在新的 CPU 进程里运行。`backward()` 触发反向执行，程序也会核对三个输入的梯度。

```python
import torch

def loss(x):
    return torch.sigmoid(x).sum()

x = torch.tensor([-1., 0., 1.], requires_grad=True)
y = torch.compile(loss, fullgraph=True)(x)
y.backward()
s = x.detach().sigmoid()
torch.testing.assert_close(x.grad, s * (1 - s))
print(x.grad)
```

```bash
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCH_LOGS="aot_joint_graph,aot_graphs" python train_graph.py
```

在课程环境的这次 CPU 编译里，`Forward graph` 和 `Backward graph` 的关键行如下。节选保留了原变量名，可以在[联合图、前向图与反向图](../../../../../../examples/pytorch-compiler/inductor/fx_stages/results/sigmoid_aot.txt)中查看完整的节点顺序。

```text
前向：sigmoid = aten.sigmoid(primals_1)
      sum_1 = aten.sum(sigmoid)
      return (sum_1, primals_1)

反向：接收 (primals_1, tangents_1)
      sigmoid = aten.sigmoid(primals_1)
      expand = aten.expand(tangents_1, [3])
      ... 用 expand 和 sigmoid 计算输入梯度
```

`sum_1` 是用户拿到的标量，`primals_1` 是留给反向的原始输入。两张图各有一个 `sigmoid`，这份产物选择了重算。`tangents_1` 由这次反向调用提供，本例的标量 loss 默认收到 1。输出的三个梯度约为 `[0.1966, 0.2500, 0.1966]`。

## 4. 练习：改变谁需要前向中间值

让 `loss` 同时返回 `s.sum()` 和 `s`，外层取出标量再调用 `backward()`。先预测前向至少要交给用户哪些值，然后在日志里找出反向的输入，检查它还会不会重算 sigmoid。再把运行方式改成 `torch.no_grad()` 下只执行前向，观察这次交给后端的图。两次都用新进程和空缓存。

一旦前向、反向或推理图交到自己的编译回调，Inductor 就可以针对这张具体的图安排[Post-grad 图改写](./post_grad.md)。
