---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 4
title: Post-grad 与交给 Lowering 的 FX 图
updated: 2026-11-28
---

# Post-grad 与交给 Lowering 的 FX 图

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

AOT 已经交付一张推理图、前向图或反向图。Inductor 还可以在这张图上做两类改变：把一串基础运算换成后端更容易实现的运算，或调整互相独立的节点，让生产者更靠近消费者。两者都发生在 **post-grad**。经过这一步，图里保留哪些计算、以什么次序访问它们，将直接影响 GraphLowering 接下来建立的计算和存储表示。

## 1. 两份 FX 图之间发生了什么

`fx_graph_readable.py` 保存内部编译入口收到的图。Inductor 做完形式整理、传播节点信息并运行 post-grad passes 后，保存 `fx_graph_transformed.py`。这两份文件可以逐条比较。要把一次变化归到具体规则，还可以在源码中查匹配式、替换式和条件，或关闭该规则做对照。[post-grad 调用位置](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L1516) · [Pass 入口](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L177)

一条图规则需要找到目标运算，还要保留其他节点仍在使用的值。例如，消费一行指数和的除法，还要读取这行每个元素的指数。即使编译器找到了计算行和的新办法，除法的另一个输入仍得有人提供。这正是下面的 Softmax 改写需要解决的问题。

## 2. Softmax 如何显式表达两项行统计量

对一行有限输入 `x`，稳定 Softmax 先求行最大值 `m`，再求 `s = Σ exp(xᵢ − m)`。每个输出是 `exp(xᵢ − m) / s`。在原图中，`m` 是一个归约的结果，`s` 是另一个归约的结果，中间隔着逐元素的减法和指数。

如果把这两个统计量放到一个运算里，后端就能一起处理它们。举例说，两块数据各自算得 `(m₁, s₁)`、`(m₂, s₂)` 后，整行最大值是 `m = max(m₁, m₂)`。两块的指数和原本相对于各自的最大值，把它们换到同一基准再相加，就得到 `s = s₁ exp(m₁ − m) + s₂ exp(m₂ − m)`。这样组织给后端留下分块归约的机会，增加的工作包括合并统计量时的缩放。具体形状下如何实现归约，由后面的阶段选择。

归档的 GPU 案例输入为 `[16384, 1024]`。把同一编译的两份 FX 图按数据依赖简写如下。`prepare_softmax_online` 提供两个统计量，逐元素输出仍使用减法、指数和除法。[改写前的 FX](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/fx_graph_readable.py) · [改写后的 FX](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/fx_graph_transformed.py)

```text
之前                                 之后
m = amax(x, dim=-1, keepdim=True)    m, s = prepare_softmax_online(x, -1)
e = exp(x - m)                       e = exp(x - m)
s = sum(e, dim=-1, keepdim=True)
out = e / s                          out = e / s
```

`prepare_softmax_pattern` 匹配最大值、移位、指数与求和之间的连接，`prepare_softmax_replacement` 用新运算提供 `m` 和 `s`，同时提供减法与指数的结果供原图其余位置继续使用。注册时还指定了 `extra_check`：该版本要求开启 `online_softmax`，且输入位于使用 Triton 后端的 CUDA 或 XPU 设备上。生成几个 kernel，要等调度和代码生成之后才能从产物中读出。[匹配式、替换式与设备检查](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L490) · [注册到 post-grad 规则表](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L875)

## 3. 只改变节点顺序也能改变后面的存储需求

设图中先后写着 `A = x @ w1`、`B = x @ w2`，最后返回两者各自的和。两个矩阵乘独立。若把 A 的求和移到产生 A 之后、产生 B 之前，两个矩阵就能先后用完。程序的输出仍是两个标量，改变的是中间矩阵同时存活的时间。

`reorder_for_locality` 从图的后方向前访问，在满足使用关系和修改边界的条件下，把生产者移近使用它的节点。对有多个消费者的值，要顾及其余使用位置；有原地修改或随机数状态等顺序约束时，可移动范围会缩小。这个 Pass 在 **FX 图**上调整局部性，后面 Scheduler 还会在**调度节点**上比较多个合法顺序的估计峰值。前一个阶段给后一个阶段提供起点。同一程序在两种起点下的实验见[降低峰值显存的节点重排](./scheduler.md#第四节-降低峰值显存的节点重排)。[FX 局部性重排](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L888)

## 4. 实验：只改变 Softmax 的图规则

将下面程序保存为 `softmax_graph.py`。在 GPU 环境运行下方命令，两次编译使用相同的输入、归约轴和数值检查，只改变 `online_softmax`。两个运行分别用新进程和空缓存。

```python
import sys
import torch

def row_softmax(x):
    e = (x - x.amax(-1, keepdim=True)).exp()
    return e / e.sum(-1, keepdim=True)

torch.manual_seed(0)
x = torch.randn(8, 128, device="cuda")
with torch.no_grad():
    f = torch.compile(row_softmax, fullgraph=True,
                      options={"online_softmax": sys.argv[1] == "on"})
    torch.testing.assert_close(f(x), torch.softmax(x, dim=-1))
```

```bash
for mode in on off; do
  TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCH_LOGS=post_grad_graphs \
    python softmax_graph.py "$mode" 2>"$mode.log"
done
```

对照两份日志里 `TRACED GRAPH` 下面的函数。哪一份用 `prepare_softmax_online` 提供指数和？逐元素指数在两份图中分别交给哪些消费者？如果只想判断这次图改写是否发生，哪一项证据最直接？也可以直接比较[这两次 GPU 编译的 FX 图](../../../../../../examples/pytorch-compiler/inductor/fx_stages/results/softmax_post_grad.txt)。

下一步，[GraphLowering](./01_realization_and_fusion.md)逐个访问这张 FX 图，把算子翻译成按下标求值的表达式、归约或外部调用。此时才会出现表达式内联与中间值物化的问题。
