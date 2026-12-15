---
order: 50
title: 论文阅读
---

# 论文阅读

## Kernel Agent 与算子优化

| 阅读笔记 | 材料 | 研究问题 |
|---|---|---|
| [KDA 的 CUDA 算子生成与正确性验证](./kda.md) | 2026 · MLSys 竞赛技术报告，附作者案例 | Agent 怎样修改和验收一个算子？为什么通过随机测试的实现仍会在真实输入上产生 NaN？ |
| [CAKE 的调度 IR 与编译器反馈](./cake.md) | 2026 · arXiv 论文 | 给定相同搜索预算，Agent 写调度 IR 和直接写 CUDA/PTX，找到的实现有何差别？ |
| [ForgeKernel 的参考实现迭代与跨算子知识复用](./forgekernel.md) | 2026 · arXiv 论文 | 一次优化产生的参考实现和硬件经验，怎样在下一次搜索里发挥作用？ |

## 按相关主题查找

| 研究主题 | 阅读笔记 |
|---|---|
| 调度 IR 与编译器反馈 | [CAKE](./cake.md) |
| Kernel 正确性与性能评测 | [KDA 的数值验证](./kda.md) · [CAKE 的等预算对照](./cake.md) |
| 优化经验与跨任务复用 | [ForgeKernel](./forgekernel.md) |
