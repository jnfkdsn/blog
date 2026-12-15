---
order: 60
title: 教材验证与参考结果
---

# 教材验证与参考结果

每篇的材料支持不同层次的判断：源码说明规则怎样选择，Pass输出说明规则怎样改变IR，设备结果说明指定输入的行为，计时说明指定配置的成本。本页把这些证据接到对应入口，便于复现、比较和继续修改。

按机制查阅见[主题索引](../coverage.md)，软件与工具身份见[版本基线](./version_baseline.md)。

## 1. 按需要选择证据

| 要检查的结论 | 对应证据 | 具体例子 |
|---|---|---|
| 某项规则为何接受或拒绝 | 固定源码判断、正例和反例 | i32偏移溢出时保留两次addptr |
| Pass确实改变了程序 | 同一输入的原生前后IR、使用的命令与工具 | Coalesce改变访存布局，清理后保留一次转换 |
| 元素映射正确 | 独立坐标推算、原生布局结果 | lane、局部槽与矩阵坐标对应 |
| 生成所需目标指令 | LLVM/PTX/AMDGCN及编译选项 | 向量访存、shuffle、MMA或MFMA |
| 指定输入结果正确 | 设备执行、独立参考、边界与保护区 | 尾部mask、零次循环和转置位置 |
| 一项选择更快或更省资源 | 相同任务的资源记录、重复对照时间 | 改变warp/stage，比较spill与耗时 |

例如综合项目中的两种布局方案都通过了数值检查，但资源与时间不同：一项使用shared交换，另一项增加global访存指令。正确性检查让两者可以继续比较，性能记录再判断该输入上的成本。

源码测试中的 `CHECK` 表达预期结果。实际运行后，把输入、命令、退出状态和生成文件一同保存，才能区分测试契约与此次观测。

## 2. 当前参考材料

本轮修订逐篇核对机制、源码和所需产物。下面列出代表入口；同一组的更多输入与变体在对应正文、实验README和报告中。

| 机制 | 参考结果 | 已执行范围 |
|---|---|---|
| 前端生成与基础改写 | [AST](../../../../../examples/triton/results/ast_frontend/report.json)、[组合规则](../../../../../examples/triton/results/canonicalization/report.json) | 前端正反例、原生Pass、偏移与矩阵匹配条件 |
| 特化与缓存 | [特化报告](../../../../../examples/triton/results/specialization/report.json) | 实际编译调用、输入/配置变化及缓存行为 |
| 线性布局与持有者 | [Linear Layout](../../../../../examples/triton/results/linear_layout/report.json)、[Blocked/Slice](../../../../../examples/triton/results/blocked_slice/report.json) | 原生映射与独立坐标枚举 |
| 地址分析与布局优化 | [Coalesce](../analysis/coalescing.md) | 原生前后IR、受控对齐与mask变量、sm_89离线目标指令；完整输入从正文进入 |
| 显式与shared布局 | [显式布局](../../../../../examples/triton/results/explicit_layouts/report.json)、[shared布局](../../../../../examples/triton/results/shared_layout/report.json) | 坐标/地址推算、原生lowering与设备数值 |
| 生命周期、分配、同步 | [分配](../../../../../examples/triton/results/shared_allocation/report.json)、[同步](../../../../../examples/triton/results/synchronization/report.json) | 原生分配与屏障、区间推演；同步插入对照与设备数值 |
| 归约、scan和数值语义 | [归约](../../../../../examples/triton/results/reduction/report.json)、[scan](../../../../../examples/triton/results/scan/report.json)、[浮点顺序](../../../../../examples/triton/results/reduction_numerics/report.json) | 真实LLVM/PTX、轴位与顺序推演、设备数值 |
| 原子与数学函数 | [原子](../../../../../examples/triton/results/atomics/report.json)、[数学函数](../../../../../examples/triton/results/math_functions/report.json) | 返回值、内存语义源码、FMA/FTZ和指定设备输入 |
| 矩阵片段、精度与指令 | [片段](../../../../../examples/triton/results/matrix_fragments/report.json)、[混合精度](../../../../../examples/triton/results/mixed_precision/report.json)、[矩阵lowering](../../../../../examples/triton/results/matrix_lowering/report.json) | 原生片段坐标、类型/模式、矩阵指令和设备比较 |
| 循环与流水 | [循环优化](../../../../../examples/triton/results/loop_optimizations/report.json)、[流水](../../../../../examples/triton/results/software_pipeline/report.json) | 原生调度/展开、槽位与状态推演、零次/短循环/尾部设备输入 |
| 算法贯通 | [Softmax](../../../../../examples/triton/results/softmax/report.json)、[GEMM](../../../../../examples/triton/results/gemm_pipeline/report.json)、[Attention](../../../../../examples/triton/results/attention_pipeline/report.json) | 各阶段产物、数值参考、练习变体与六轮配置对照 |
| 工具链与运行时 | [目标工具链](../../../../../examples/triton/results/target_toolchain/report.json)、[启动](../../../../../examples/triton/results/kernel_runtime/report.json) | LLVM/PTX/目标装配、装载/参数/stream与实际调用 |
| 搜索与工作分配 | [代价模型](../../../../../examples/triton/results/cost_model/report.json)、[分配](../../../../../examples/triton/results/work_distribution/report.json)、[自动调优](../../../../../examples/triton/results/autotuning/report.json) | 剪枝、候选计时、选择/缓存/state hook与指定设备数值 |
| 布局综合项目 | [项目基线](../../../../../examples/triton/results/layout_project/report.json) | 两方案24组GPU检查、六轮交替计时；候选工具入口已核对，学习者规则待实现 |
| 工程工具 | [环境](../../../../../examples/triton/results/tooling/environment.json)、[构建检查](../../../../../examples/triton/results/tooling/build/report.json)、[调试](../../../../../examples/triton/results/tooling/debug/report.json) | 源码/工具身份、FileCheck正反例、类型诊断、三个阶段reproducer重放 |

各章报告中的检查次数对应各自输入矩阵，有些章节共享同一组实验。阅读时按输入与结论对应查找，不把次数相加当作覆盖率。

2026-12-03 的原理补强保留上述参考结果，另补两项编译器侧对照：

| 问题 | 新增入口与产物 | 验证范围 |
|---|---|---|
| 分支汇合和循环回边怎样进入同步判断 | [控制流输入与命令](../../../../../examples/triton/synchronization/README.md)、[原生屏障结果](../../../../../examples/triton/results/synchronization/control_flow/report.json) | 两份完整 IR 经原生分配和屏障分析；分支例 1 条、回边例 3 条静态屏障。未执行新设备测试 |
| LLVM 的某项改写能否归因到具体 Pass | [InstCombine 观察脚本](../../../../../examples/triton/target_toolchain/observe_llvm_pass.py)、[前后结果与工具身份](../../../../../examples/triton/results/target_toolchain/instcombine/report.json) | 匹配版本的 `opt -passes=instcombine -verify-each`；与既有完整 O3 输出分别记录 |

## 3. 稀疏与不规则计算

[十一章专题](../irregular/index.md)沿用 Triton 3.8.0，在原有模型/编译器主线之后连接运行时索引、专家计算、现代路由、EP 和设备端通算融合。

| 内容 | 结果入口 | 已执行范围 |
|---|---|---|
| Transformer/FFN 与 MoE | [小模型](../../../../../examples/triton/results/irregular/model.json)、[MoE](../../../../../examples/triton/results/irregular/moe.json) | CPU 因果性、KV cache、行独立；两种专家顺序及输入/路由/权重梯度 |
| 索引与分发 | [坐标](../../../../../examples/triton/results/irregular/indexing.json)、[排列](../../../../../examples/triton/results/irregular/routing.json)、[GPU](../../../../../examples/triton/results/irregular/dispatch_gpu.json) | 多维坐标及伴随；24 组排列、10 组 GPU 分发/合并 |
| 间接访存 | [产物与数值](../../../../../examples/triton/results/irregular/indirect/report.json) | 6 种特化的 IR/PTX/SASS、孤立 Coalesce、10 项 GPU 检查 |
| Grouped 与块稀疏 | [Grouped](../../../../../examples/triton/results/irregular/grouped/report.json)、[BSR](../../../../../examples/triton/results/irregular/sparse/report.json) | 15 组 GEMM、动态元数据与 worker 计时；6 组 BSR GPU 和 CPU MoE 稀疏等价 |
| 完整层 | [MoE 层](../../../../../examples/triton/results/irregular/layer/report.json) | 4 组端到端、变化输入的 CUDA Graph；4 种输入下整层与分项六轮计时 |
| 现代 MoE | [CPU 参考](../../../../../examples/triton/results/irregular/modern_moe.json) | 12 组路由与逐行参考，细分求和、共享支路、选择偏置与组限制 |
| 专家并行 | [四进程结果](../../../../../examples/triton/results/irregular/expert_parallel.json) | CPU/Gloo 实际变长 All-to-All；五组路由的计数、身份往返、专家与加权结果 |
| 路由梯度与粒度 | [解析与微分](../../../../../examples/triton/results/irregular/routing_gradients.json) | CPU FP64 四组 Jacobian、批次辅助梯度、偏置与共同平移、细分成本 |
| 通算协议与成本 | [事件与推导](../../../../../examples/triton/results/irregular/ep_protocol.json) | CPU 两代槽位完整交错及三类错误、八组通信量、3616 组容量、六组 tile 覆盖、七组流水成本；未运行多 GPU 通信 |

本组 GPU 目标为 RTX 4060 Laptop sm_89，未另采 NCU 硬件计数器；块稀疏的完整 SDD/DSD GPU MoE、训练反向与 GPU 多卡网络/重叠实测留作扩展。EP 的新证据来自本机 CPU 进程，固定外部源码版本见[实验入口](../../../../../examples/triton/irregular/README.md)。两项集中练习的作者参考分别通过 24/30 组检查，学习者 TODO 保留。

## 4. 现代架构与其他后端

| 目标内容 | 实际材料 | 设备范围 |
|---|---|---|
| Tensor Descriptor | [18组离线编译与边界对照](../../../../../examples/triton/results/descriptors/report.json) | sm_89路径36项数值/保护区；sm_90/100未执行 |
| Hopper/Blackwell矩阵 | [矩阵选择、WGMMA和TMEM](../../../../../examples/triton/results/modern_matrix/report.json) | 18组离线编译，sm_89路径24项数值；现代目标未执行 |
| Warp specialization | [四组SM100产物](../../../../../examples/triton/results/warp_specialization/report.json)、[协议推演](../../../../../examples/triton/results/warp_specialization/protocol.json) | CPU有限状态推演与离线编译；未在SM100执行 |
| AMD CDNA | [gfx942/gfx950](../../../../../examples/triton/results/amd_backend/report.json) | 主例、指令形状和归约长度变体共18组离线编译；无AMD设备数值 |
| NPU适配与目标机制 | [两个快照的源码与测试](../../../../../examples/triton/results/npu_backend/report.json) | 三份上游测试、地址与mask推演；未运行NPU Pass或设备 |

GPU实测使用RTX 4060 Laptop，目标sm_89。Hopper、Blackwell和AMD产物用于观察对应后端的表示与指令选择。NPU章节解释固定源码中的分支、空间传播和同步规则，其完整工具链与部署兼容性待实际联调。

## 5. 复现时从哪一步开始

先选要检验的判断，再运行它的最小入口。命令从工作区根目录执行：

```bash
# 核对当前Python安装包、源码和原生工具
artifacts/venvs/inductor-gpu/bin/python \
  blog/examples/triton/tooling/inspect_environment.py

# 执行原生Pass，并检查输出与一个应失败的对照
python3 blog/examples/triton/tooling/verify_tools.py

# 比较两种布局的实际GPU结果，然后进行交替计时
artifacts/venvs/inductor-gpu/bin/python \
  blog/examples/triton/layout_project/observe.py --check --bench
```

前两项在CPU上运行。第三项需要sm_89设备访问，先检查数值再计时。其他主题使用正文链接的实验README；选定结果在 `results/`，默认重跑输出在 `runs/`，可以直接比较输入、配置和产物。

完整 `.mlir`、`.ttir` 或 `.ttgir` 输入能交给对应工具；文本摘录与指令清单用于阅读。文件用途由脚本和README说明，不根据扩展名猜测它是否包含完整模块。

## 5. 局部实现与项目状态

T1使用真实C++ Pattern与原生IR检查，当前检查器核对偏移值、地址链和返回关系。T2/T3作者参考分别完成独立构建，新二进制通过五组访存宽度检查与七组归约lowering检查。它们的验证到LLVM dialect，修改版设备结果尚未记录。

公开任务保留关键实现供学习者完成。综合项目已准备输入、基线、候选工具交接和设备评估，候选规则、扩展测试和项目结论由学习者继续实现。课程已生成、作者验证通过、用户已读和用户独立完成按各自证据记录。

### 后续验证范围

有限输入的数值对照支持该输入范围；同步协议的有限模型与源码分析共同解释机制，完整目标实现仍需设备验证。

早期批量稿的[编译记录](../../../../../examples/triton/results/course/compile_summary.json)和数值结果继续保留原始输入与日期。现行正文使用各主题的逐篇证据，历史材料用于版本与改写对照。
