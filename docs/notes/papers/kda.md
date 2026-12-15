---
order: 1
title: KDA 的 CUDA 算子生成与正确性验证
---

# KDA 的 CUDA 算子生成与正确性验证

**主读原文**　*Developing GPU Kernels with Agentic Loops* 是 HAN Lab Kernel Mafia 为 MLSys 2026 FlashInfer 竞赛撰写的技术报告。KDA 项目首页也把这份 PDF 列为技术报告。摘要和图 1 给出研究问题，第 3 节的图 2、图 3 分别解释一次改动怎样通过验收、整个开发过程怎样组织。[技术报告 PDF](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf) · [KDA 项目首页](https://nvlabs.github.io/kda/)

**补充案例**　团队在 2026 年 9 月 27 日发表了 *KDA²: Kernel Design Agents (KDA) optimize Kimi Delta Attention (KDA)*。标题里前一个 KDA 是开发工具，后一个是被优化的注意力算子。下文关于随机输入、数值下溢和开发顺序的实验都来自这篇文章。[作者案例](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)

## 技术报告怎样组织一次优化

算法 1 的起点是算子定义、用来核对数值的 PyTorch 参考实现，以及需要跑快的一组工作负载。作者把工作拆成有具体验收条件的小任务。Claude 在仓库里改代码、编译并测试。Codex 独立检查这一步的证据，例如计时是否使用约定的性能基线、正确性是否覆盖了要求的形状。发现遗漏时，反馈会回到当前任务，促使实现者补测或重写。这也是报告中图 2 的循环。[报告第 3.1 节](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf)

图 3 把视角拉到整个算子。先从仓库和 KernelWiki 中找有用的实现思路，再结合测试和 Nsight Compute 的测量逐轮修改。最后在目标形状上比较候选；小输入和大输入如果各有更快的实现，就生成按形状选实现的分派代码。图 2 解释谁判断一项修改是否完成，图 3 解释多轮修改最终交付什么。[报告第 3 节](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf)

## 谁决定一次修改值得保留

KDA 从一份任务约定开始：给出算子的输入、参考输出、数值误差要求和性能基线。Agent 检查现有实现，提出一个可以测试的改动。候选代码先通过正确性检查，再在目标设备上计时。每一轮留下改了什么、测到什么、据此保留或放弃候选的记录。这里有一个容易忽视的依赖：如果测试用例漏掉了某类输入，那么反复搜索最快实现的过程，也可能反复奖励恰好在这类输入上算错的方案。[KDA 工作流](https://github.com/NVlabs/kda/blob/main/docs/agent-flow.md)

## 随机测试中快了 3.57 倍的候选

Kimi Delta Attention 要把之前的状态传给后续位置，门控系数决定旧状态衰减得多快。作者在 NVIDIA B300 上测试的一个 TIRx 实现，把序列切成 64-token 的块，在块内计算累计衰减，并用它作除法的分母。随机输入中的衰减较浅，分母仍然可以表示。候选通过了这组测试，作者一度测出 3.57 倍加速。换成真实模型输入，分母下溢为零，该候选在作者测试的每个真实用例上都产生了 NaN。[作者对失败候选的分析](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)

这次失败改变了候选的验收条件。团队加入深衰减、饱和门控、边界序列长度等输入，用它们主动触发随机数据很少覆盖的数值情形。阅读加速比时，值得把实现和用例一起记下来：3.57 倍描述的是一个后来被淘汰的候选，继续比较性能应从通过新测试的实现开始。[作者的验收与复测记录](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)

## 先优化一种形状，还是同时处理所有形状

作者还比较了两种开发顺序。一组先优化固定长度的核心计算，再扩展到其他形状；另一组从第一轮起就同时处理全部形状，包括变长序列的偏移计算。硬件都是 B300，两组各用 14 小时。单形状测试的中位耗时是 0.9 分钟，全量测试是 1.9 分钟；在这次实验中，两组分别完成了 248 次和 159 次硬件测试。[作者的开发顺序对照实验](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)

这和前面的 NaN 案例回答了两个不同的问题。开发时，固定一种形状能缩短从改动到获得反馈的时间，也能让 Agent 先把核心计算写对。验收时，真实输入中更深的衰减和更多序列长度决定了候选能否用于完整工作负载。前一个实验要读的是迭代速度，后一个要读的是正确性覆盖。
