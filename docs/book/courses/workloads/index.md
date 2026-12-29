---
area: 模型与执行
order: 40
description: 拆开一个小型 Transformer，跟踪从第一次前向到连续生成的计算与缓存。
---

# AI 模型与工作负载分析

给一份模型权重，需要多大显存才能运行？光数参数就会漏掉一件事。两条请求即使用同一份权重，已经读过的文本也可能完全不同。执行时要保存什么、保存多久、下一次调用还要读多少，都取决于模型的用法。

[解码实验包](../../../../examples/labs/index.md#workloads)带有两篇共用的模型定义。跟着一条请求，逐步核对每次输入了几个编号、留下了多少键值。

这里可以从矩阵乘法和向量加法直接读起。两篇选讲共用一个有两个解码层的小模型，每一步都能在 CPU 上复算。

<!-- chapters -->

## 序列中的全局依赖与跨调用状态

- [第 4 章选讲　Transformer 的一次前向](./decoder/forward.md)　追踪一个位置怎样读前文，并在最后一层得到词表上的分数。
- [第 5 章选讲　从预填充到逐步解码](./decoder/generation.md)　跟随一次连续生成，对照发给用户的 token 和各层已经算过的前缀。

<!-- /chapters -->

沿着同一份输出，可以去[编译路线](../../compiler/paths/shapes.md)研究程序的复用条件，也可以去[推理路线](../../infra/paths/requests.md)计算并发请求需要的空间。

## 其他工作负载

[专家路由](../../../notes/compile/triton/irregular/02_moe_semantics.md)里也有输入改变工作量的现象。这次变化的是各个专家收到的 token 数。课程还会覆盖从一次预测到参数更新、卷积、推荐模型、图和多模态计算。详见[完整范围](../../compiler/curriculum.md#course-workloads)。
