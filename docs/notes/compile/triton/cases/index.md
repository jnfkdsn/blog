---
order: 120
title: 算法贯通与综合项目
---

# 算法贯通与综合项目

本组内容的阅读位置见[完整路线](../chapter_plan.md)，按机制查找文章见[主题索引](../coverage.md)。

1. [Softmax：从块表达式到并行归约](./softmax.md)
2. [GEMM：布局、矩阵指令与流水贯通](./gemm.md)
3. [Attention：在线归约、融合与存储代价](./attention.md)
4. [综合项目：布局与通信优化的完整评估](./project.md)

继续研究运行时索引和不规则任务，可进入[稀疏与不规则计算十一章](../irregular/index.md)：先补齐 Transformer/FFN/MoE 的模型关系，再完成分发、Grouped GEMM、块稀疏与整层测量，随后学习现代路由、专家并行和设备端通算融合。
