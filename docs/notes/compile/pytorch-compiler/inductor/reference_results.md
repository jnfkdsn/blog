---
order: 90
next: false
title: 实验与参考结果
updated: 2026-11-29
---

# 实验与参考结果

本页按编译阶段收录程序与结果。[主题索引](./coverage.md)可查对应的优化。`pre_grad/` 和 `stages/` 按阶段安排实验，`baseline/`、`fusion/`、`reduction/` 分别提供带宽基准、物化与融合、归约代码生成的对照。

<a id="pre-grad-results"></a>

## 第一章：Pre-grad 高层图改写

本组使用 PyTorch `2.14.1+cu126`，commit `5c4886908584029761b579af026dcfb627c84070`。[输入模型](../../../../../examples/pytorch-compiler/inductor/pre_grad/models.py)与[规则观察脚本](../../../../../examples/pytorch-compiler/inductor/pre_grad/observe.py)执行实际上游规则，分别保存步骤前后的 FX 图。

| 机制 | 参考 FX 与报告 | 观察的决定 |
|---|---|---|
| Normalization Pass | [先后顺序](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/split_ordered.txt)、[完整阶段入口](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/stage_ordered.txt) | 对照 before/normalized 中的调用、尺寸和维度；后续片段供 split/cat 一节使用 |
| 分支批量化 | [同形状](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/batch_equal.txt)、[形状不同](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/batch_mismatch.txt)、[存在依赖](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/batch_dependent.txt)、[公共输入](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/batch_lhs.txt) | 组键与独立性，bmm 和宽矩阵乘两种组织 |
| split/cat | [逆序](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/split_reversed.txt)、[额外使用者](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/split_shared.txt)、[嵌套切分](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/nested_splits.txt) | 区间顺序、重叠需求和分段编号 |
| Conv–BN | [eval](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/conv_eval.txt)、[额外消费者](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/conv_extra.txt)、[训练模式](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/conv_train.txt)、[固定参数](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/conv_frozen.txt) | 参数变换与使用者、状态、固定参数条件 |

[CPU 报告](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/rules/report.json)记录 13 组结构变化和三组输入数值核对。[GPU 脚本](../../../../../examples/pytorch-compiler/inductor/pre_grad/benchmark.py)把选定的前后图分别编译，[GPU 报告](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/report.json)保存五组输入的数值核对、逐轮计时与产物哈希。

| GPU 案例 | 改写前生成代码 | 改写后生成代码 |
|---|---|---|
| 三个小 linear 分支 | [before](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_small/before/output_code.py) | [after](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_small/after/output_code.py) |
| 三个较大 linear 分支 | [before](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_large/before/output_code.py) | [after](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_large/after/output_code.py) |
| 小特征图 Conv–BN | [before](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_small/before/output_code.py) | [after](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_small/after/output_code.py) |
| 较大特征图 Conv–BN | [before](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_large/before/output_code.py) | [after](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_large/after/output_code.py) |
| split/cat 原序拼回 | [before](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/split/before/output_code.py) | [after](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/split/after/output_code.py) |

每份代码的同目录还保存 readable/transformed FX 与融合前后 IR。GPU 为 RTX 4060 Laptop GPU，float32，关闭 TF32 和 CUDA Graphs；每轮预热后用 CUDA Event 包围 100 次宿主调用，六轮交替顺序，报告各轮每次调用时间与中位数。这种计时包含宿主提交间隙。源码和脚本哈希、命令及验证范围见[来源记录](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/manifest.json)。

从 blog 根目录运行：

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py
python examples/pytorch-compiler/inductor/pre_grad/benchmark.py
```

两份脚本默认在 `pre_grad/runs/<时间戳>/` 保存本次结果。第一条只需 CPU，第二条需要 CUDA 设备。正文给出了各小节的案例选择和修改任务。

<a id="stage-results"></a>

## 第 ②—⑦ 章：AOT 到存储与运行

2026-11-29 在同一 PyTorch commit、RTX 4060 Laptop 上新增以下材料。CPU 规则实验与 GPU 全链路实验分别记录；U1/U2 的旧快照继续按原日期引用。[来源记录](../../../../../examples/pytorch-compiler/inductor/stages/results/manifest.json)包含命令、版本、配置、脚本和产物哈希。

### 源码判断与局部策略练习

[practice.py](../../../../../examples/pytorch-compiler/inductor/stages/practice.py)配套第 ②、⑥ 章的两项实现。独立的[来源记录](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/manifest.json)保存此次补充的命令、环境和文件哈希。

| 内容 | 参考材料 | 关键结果 |
|---|---|---|
| AOT 默认保存选择 | [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/aot-baseline/report.json) | 长度 4 时 x/s 权重为 19/34，保存 x；报告含真实网络和割边 |
| 标记 sigmoid 的参考策略 | [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/aot-reference/report.json) · [64 元素前向](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/aot-reference/n64/forward.py) · [反向](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/aot-reference/n64/backward.py) | 4/63 保持默认，64 禁止重算 sigmoid；实际前向保存 `s*(1-s)`，三组值与梯度通过 |
| 原配置提议 | [CPU 配置](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/configs-baseline/report.json) · [GPU 结果](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/gpu-baseline/gpu/report.json) | 当前短行搜索留下 XBLOCK=1，单候选直接采用 |
| 扩大提议列表 | [CPU 配置](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/configs-reference/report.json) · [GPU 结果](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/gpu-reference/gpu/report.json) | 新增 2/4 后实际测量三个候选，本次仍选 1；三组数值通过 |
| 局部性、物化、依赖匹配 | [隔离判断记录](../../../../../examples/pytorch-compiler/inductor/stages/results/source_decisions/decision-probes.json) | 实际移动调用；真实 Pointwise 的读取/操作计数；同位置、偏移、异 buffer、原子写的匹配结果 |

AOT 实验使用真实划分器与 FX 执行回调；配置的 CPU 实验使用记录的设备描述，GPU 实验则实际编译运行。候选实测用于解释这次选择，扩大候选的跨形状性能收益仍需后续比较。存储源码推演继续对照下面原有的 wrapper，不重复计时。

### 图规则与前反向划分

[graphs.py](../../../../../examples/pytorch-compiler/inductor/stages/graphs.py)提供 `aot / post / all` 三个入口。[CPU 报告](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/report.json)含 14 组案例，每组三组数值，三个 AOT 案例还检查梯度。

| 机制 | 选定输出 | 需要对照什么 |
|---|---|---|
| 常量折叠 | [before](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/constant_before.py) / [after](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/constant_after.py)；[运行时输入](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/runtime_after.py) | full 的填充值、依赖 x 的乘法 |
| 保存与重算 | [默认前向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/save_sigmoid_fw.py) / [反向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/save_sigmoid_bw.py)；[最小割前向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/recompute_sigmoid_fw.py) / [反向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/recompute_sigmoid_bw.py) | 前向额外输出与反向输入，sigmoid 在哪里计算 |
| 返回激活 | [前向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/returned_sigmoid_fw.py) / [反向](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/returned_sigmoid_bw.py) | 用户返回值、反向保存值及别名 |
| 无效复制 | [内部 clone](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/clone_internal_after.py) / [输出 clone](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/clone_output_after.py) | 复制删除与输出独立性 |
| reinplace | [内部结果](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/index_local_after.py) / [保留旧值](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/index_live_after.py) / [输入只读](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/index_input_after.py) / [输入回写](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/index_mutating_after.py) | index_put 与 index_put_、末尾 copy_ |
| FX 局部性 | [before](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/locality_before.py) / [after](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/locality_after.py) | mm 与 sum 的先后顺序 |
| 自定义 pattern | [普通链](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/double_relu_after.py) / [共享中间值](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/double_relu_shared_after.py) | 匹配根、使用次数与替换结果 |

另存一组[Attention 轴回归](../../../../../examples/pytorch-compiler/inductor/stages/results/attention-axis-regression/report.json)：相同形状下，最后一维 softmax 通过数值对照；倒数第二维仍被替换成 SDPA，数值检查失败。[复现脚本](../../../../../examples/pytorch-compiler/inductor/stages/attention_axes.py)将失败保留为诊断数据，与下面通过检查的常规案例分开记录。

### GPU 编译与运行

[gpu.py](../../../../../examples/pytorch-compiler/inductor/stages/gpu.py)每次运行一个案例，保存 Joint 前后图、后端 FX、融合前后 IR、生成代码及报告。下列代码与报告的同目录保存对应中间产物。

| 案例 | 参考代码与报告 | 已观察的变化 |
|---|---|---|
| Attention 标准模式 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/attention/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/attention/report.json) | SDPA/Flash Attention 调用；[Joint 前后图](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/attention/joint_after.py) |
| Attention 改为 sigmoid | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/attention_sigmoid/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/attention_sigmoid/report.json) | 保留 bmm、逐元素激活及第二个 bmm |
| 默认 padding 判断 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pad_default/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pad_default/report.json) | 原尺寸库 mm |
| 强制观察 padding | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pad_forced/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pad_forced/report.json) | 补零 kernel 与对齐后的 mm |
| 转置视图 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/view/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/view/report.json) | wrapper 返回视图，无计算 kernel |
| 转置再拉平 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/flatten/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/flatten/report.json) | 一个重排/复制 kernel |
| 默认 GEMM | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/gemm_default/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/gemm_default/report.json) | 库 mm 与后处理 kernel |
| 分开的 Triton 模板 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/template_separate/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/template_separate/report.json) | GEMM 与后处理两个 kernel |
| 模板 epilogue | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/template_fused/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/template_fused/report.json) | 矩阵累加后直接加 bias、ReLU，最后写出 |
| 峰值调度关闭 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/peak_baseline/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/peak_baseline/report.json) | 两个矩阵同时活跃 |
| 峰值调度开启 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/peak_reorder/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/peak_reorder/report.json) | 先消费一条分支；[候选估计](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/peak_reorder/memory.txt) |
| buffer 复用 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/reuse/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/reuse/report.json) | 第三次 mm 使用第一次结果的旧存储 |
| 关闭编译器复用 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/no_reuse/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/no_reuse/report.json) | 释放旧引用后重新分配；allocator 仍可回收 |
| 返回旧结果 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/live/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/live/report.json) | 保留第一份结果，增加同时活跃存储 |
| combined 内存池 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pool/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/pool/report.json) | 两半池区间及先后复用 |
| CUDA Graphs | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/cudagraph/output_code.py) · [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/gpu/cudagraph/report.json) | profiler 出现 cudaGraphLaunch，当前案例稍慢 |

三组不同数值输入通过检查，调用计时保存三轮预热后的中位数，使用 L2 flush，包含主机提交间隙。`template_*` 显式开放本机的小 GPU 模板候选并限定 Triton，`pad_forced` 强制观察补零；各自默认方案单独列出。峰值重排案例关闭早期 FX locality，以看到 Scheduler 的实际换序。

### 索引、归约配置与缓存

| 观察 | 参考材料 | 证据 |
|---|---|---|
| 范围化简 | [索引报告](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/index/report.json) | j 范围 16/17 时，除法与取模是否消去；枚举检查 |
| 短行 persistent | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/short/output_code.py) / [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/short/report.json) | XBLOCK=1、1 warp、42 registers/thread |
| 同形状 looped | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/short-looped/output_code.py) / [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/short-looped/report.json) | XBLOCK=2、R0_BLOCK=1024、8 warps、18 registers/thread |
| 短行扩大搜索 | [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/autotune/report.json) | 候选筛选后仍一个配置，warp 数为 8 |
| 3001 列的配置竞争 | [代码](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/long-autotune/output_code.py) / [报告](../../../../../examples/pytorch-compiler/inductor/stages/results/codegen/long-autotune/report.json) | 六个候选的配置、资源和真实时延，最终选择 |
| 四进程缓存对照 | [完整报告](../../../../../examples/pytorch-compiler/inductor/stages/results/cache/report.json) / [图缓存命中](../../../../../examples/pytorch-compiler/inductor/stages/results/cache/graph_cache.json) / [底层缓存](../../../../../examples/pytorch-compiler/inductor/stages/results/cache/kernel_cache.json) | miss/hit、调优记录读取、首次与第二次调用 |

[codegen.py](../../../../../examples/pytorch-compiler/inductor/stages/codegen.py)用隔离缓存观察本次编译与调优，另存选中程序的三轮调用计时；候选 kernel 计时和完整调用计时分别记录。[cache.py](../../../../../examples/pytorch-compiler/inductor/stages/cache.py)在四个新进程间共享新建目录，比较各层缓存。首次调用采用同步墙钟计时，包含前端、编译检查及装载。

```bash
python examples/pytorch-compiler/inductor/stages/graphs.py all
python examples/pytorch-compiler/inductor/stages/gpu.py peak_reorder
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --cols 3001 --autotune
python examples/pytorch-compiler/inductor/stages/cache.py
```

GPU 实验按顺序执行。新结果默认写入 `stages/runs/`，也可传 `--out <新目录>`；学习时按正文选择相应小组，无需一口气运行全部案例。

## U0：从一个模型开始

[观察脚本](../../../../../examples/pytorch-compiler/inductor/baseline/inspect_model.py)使用三个长度为 4096 的 CUDA 输入。打开其中的 `Model.forward()` 就能修改待编译程序；文件中的编译、数值检查和导出步骤可以直接阅读。

| 参考文件 | 阅读内容 |
|---|---|
| [FX 图](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/fx_graph_readable.py) | 三个张量运算如何连接 |
| [融合前 IR](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/ir_pre_fusion.txt) | 输入、输出与每个位置的计算 |
| [融合后 IR](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/ir_post_fusion.txt) | Scheduler 最终保留的节点 |
| [生成代码](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/output_code.py) | 输出分配、kernel 内部计算与调用 |
| [运行说明](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/run_info.json) | 版本、设备、输入与数值验证状态 |

这组参考结果经过 GPU 执行与 eager 数值对照；计时学习使用另一份 [measure.py](../../../../../examples/pytorch-compiler/inductor/baseline/measure.py)，参考数据是[拷贝与启动开销报告](../../../../../examples/pytorch-compiler/inductor/baseline/results/bandwidth/u0_report.json)，其来源见[记录说明](../../../../../examples/pytorch-compiler/inductor/baseline/results/bandwidth/run_info.json)。

在 blog 根目录、已激活的 GPU Python 环境中执行：

```bash
python examples/pytorch-compiler/inductor/baseline/inspect_model.py
python examples/pytorch-compiler/inductor/baseline/measure.py
```

脚本会打印新结果的位置：`examples/pytorch-compiler/inductor/baseline/runs/<本次运行>/`。可以把 `forward()` 改为同时返回中间值和最终值，再比较两次产物中的返回值、节点和 store。

## Scheduler 之前的 FX 图

| 阶段 | 对照材料 | 从哪里看出变化 |
|---|---|---|
| Pre-grad | [新版规则与 GPU 实验](#pre-grad-results) | 规范化、参数变换、区间整理与分支批量化 |
| AOT | [CPU 联合图、前向图与反向图](../../../../../examples/pytorch-compiler/inductor/fx_stages/results/sigmoid_aot.txt) | 对照前向的返回元组和反向的输入，沿两图中的 sigmoid 找到重算 |
| Post-grad | [同一 GPU 输入开关 online_softmax 的两张图](../../../../../examples/pytorch-compiler/inductor/fx_stages/results/softmax_post_grad.txt) | 行最大值和指数和分别由哪些节点提供 |

图摘自 PyTorch 2.14.1 实验的日志，保留了计算节点，去掉时间戳和源码位置注释。两组程序及数值检查分别见 [AOT 实验](./02_aot_joint.md)与 [Post-grad 实验](./03_post_grad.md)。

## U1：按案例打开完整产物

[GraphLowering](./04_lowering.md) 和 [Scheduler](./05_scheduler.md) 共用 U1 的实验与快照。可以按当前阶段选择一组对照。

| 学习段 | 本次打开哪些案例 | 在产物中找什么 |
|---|---|---|
| [表达式与物化](./04_lowering.md#materialization) | `chain/observable` 回顾；重点对比 `reuse3/reuse5` | 融合前的加法计算体、写出结果与消费者读取 |
| [物化时机与重算成本](./04_lowering.md#materialization) | `tone_box3x3_default/realized` | `tanh` 重复展开、中间存储、kernel 数与耗时 |
| [融合与读写依赖](./05_scheduler.md#fusion) | `observable` → `stencil_observable` → `softmax_manual` | 前后节点变化、索引关系和最终 load/store |
| [横向融合](./05_scheduler.md#horizontal) | 联合检查器中的共享大输入与小 bias 分支 | 两种策略下的 kernel 数及同输入时间 |
| [循环重排](./05_scheduler.md#loops) | `transpose_consumer/transpose_no_reorder` | 同一程序换序前后的索引和 kernel 数 |
| [不同方向的归约融合](./05_scheduler.md#mixed-reductions) | `col_and_row_sums` | 两个归约轴、workspace 与后续列汇总 |

[节点重排](./05_scheduler.md#peak-memory)已有 CPU 估计示例保留为历史资料；本次新增 GPU 换序、调度估计与实际峰值对照，见上面的阶段结果。

先看 [cases.py](../../../../../examples/pytorch-compiler/inductor/fusion/cases.py)中的函数，再通过 [observe.py](../../../../../examples/pytorch-compiler/inductor/fusion/observe.py)运行选定案例：

```bash
python examples/pytorch-compiler/inductor/fusion/observe.py reuse3 reuse5
```

所有案例的一轮历史运行汇总在 [report.json](../../../../../examples/pytorch-compiler/inductor/fusion/results/report.json)。相关历史性能数字引用这份报告，保留原始数值并在正文按毫秒取舍显示位数。表中链接指向这轮运行的原始产物，历史源码与缓存路径注释也一并保留。原始记录中的 `linear_relu` 保留为矩阵乘贯通案例的库调用对照资料。

| 案例 | 输入图 | 调度 IR | 生成代码 | 来源与配置 |
|---|---|---|---|---|
| `chain` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/chain/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/chain/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/chain/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/chain/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/chain/run_info.json) |
| `observable` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/observable/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/observable/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/observable/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/observable/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/observable/run_info.json) |
| `reuse3` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse3/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse3/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse3/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse3/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse3/run_info.json) |
| `reuse5` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse5/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse5/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse5/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse5/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/reuse5/run_info.json) |
| `softmax_manual` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_manual/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_manual/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_manual/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_manual/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_manual/run_info.json) |
| `softmax_aten` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_aten/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_aten/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_aten/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_aten/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/softmax_aten/run_info.json) |
| `rmsnorm_manual` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_manual/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_manual/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_manual/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_manual/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_manual/run_info.json) |
| `rmsnorm_aten` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_aten/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_aten/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_aten/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_aten/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/rmsnorm_aten/run_info.json) |
| `col_and_row_sums` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/col_and_row_sums/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/col_and_row_sums/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/col_and_row_sums/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/col_and_row_sums/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/col_and_row_sums/run_info.json) |
| `transpose_consumer` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_consumer/run_info.json) |
| `transpose_no_reorder` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_no_reorder/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_no_reorder/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_no_reorder/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_no_reorder/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/transpose_no_reorder/run_info.json) |
| `stencil_observable` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/stencil_observable/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/stencil_observable/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/stencil_observable/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/stencil_observable/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/stencil_observable/run_info.json) |
| `tone_box3x3_default` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_default/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_default/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_default/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_default/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_default/run_info.json) |
| `tone_box3x3_realized` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_realized/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_realized/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_realized/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_realized/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/tone_box3x3_realized/run_info.json) |
| `linear_relu` | [FX](../../../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/fx_graph_readable.py) | [融合前](../../../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/ir_pre_fusion.txt) / [融合后](../../../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/ir_post_fusion.txt) | [代码](../../../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/output_code.py) | [记录](../../../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/run_info.json) |


### 转置的交替测量

输入为 `4096 × 4096` 的 float32 方阵，两个版本都返回指数矩阵及转置加一的结果。此前 RTX 4060 Laptop GPU 的六轮交替复测记录给出的中位数为：开启循环重排 0.932 ms（1 个 kernel），关闭 1.361 ms（2 个 kernel）。11 月 26 日保存的 U1 教材快照记录了这两个中位数。另一次[归档运行](../../../../../examples/pytorch-compiler/inductor/fusion/results/report.json)的耗时排序相反，可用于对照编译结构；该 JSON 记录的是单次运行，并未保存上述六轮的逐轮采样。

## 独立练习

[学习者文件](../../../../../examples/pytorch-compiler/inductor/fusion/exercises/u1_fusion_choices.py)的第一个 TODO 对应 GraphLowering 的物化计数预测，第二个对应 Scheduler 的横向融合策略。可用 `--part 1` 或 `--part 2` 单独检查。两项一起检查时传入实现文件：

```bash
python examples/pytorch-compiler/inductor/fusion/check_u1_exercise.py \
  examples/pytorch-compiler/inductor/fusion/exercises/u1_fusion_choices.py
```

<a id="u2-results"></a>

## U2：行最大值的三种计算安排

同一个 `x.amax(dim=1)` 在 RTX 4060 Laptop GPU 上生成了以下几种程序。[归约代码生成一章](./06_kernel_codegen.md)按数据从哪一行读入、部分最大值保存在哪里、由谁写出结果来阅读它们。

| 输入与改变的条件 | 实际产物 |
|---|---|
| 4096 × 1000，开关 persistent | [整行 kernel](../../../../../examples/pytorch-compiler/inductor/reduction/results/short/output_code.py) · [同形状循环 kernel](../../../../../examples/pytorch-compiler/inductor/reduction/results/short_loop/output_code.py) |
| 4096 × 8193，默认策略 | [五轮读取的 kernel](../../../../../examples/pytorch-compiler/inductor/reduction/results/long/output_code.py) |
| 4 × 1048576，开关 split，两组都关闭 cooperative | [拆分后的 IR](../../../../../examples/pytorch-compiler/inductor/reduction/results/split/ir_pre_fusion.txt) · [分两层汇总](../../../../../examples/pytorch-compiler/inductor/reduction/results/split/output_code.py) · [单 kernel 循环](../../../../../examples/pytorch-compiler/inductor/reduction/results/unsplit/output_code.py) |
| 2048 × 3001，读码练习 | [练习 kernel](../../../../../examples/pytorch-compiler/inductor/reduction/results/exercise/output_code.py) |

[GPU 报告](../../../../../examples/pytorch-compiler/inductor/reduction/results/report.json)记录各组的编译选项、实际 launcher 配置、与 eager 的数值核对、中位耗时和生成代码哈希。[实验脚本](../../../../../examples/pytorch-compiler/inductor/reduction/observe.py)可按案例名复现，默认依次运行六组。

## 本地运行与结果保存

代码目录为 `examples/pytorch-compiler/inductor/`。各单元的 `results/` 保存选定参考结果，自己的运行写入 `runs/`；Git 忽略反复运行的输出、缓存与虚拟环境。需要保存一份新结果作为学习笔记时，再选择相应产物加入 `results/`，补充版本、输入、选项和验证记录。

已配置本工作区环境时，可以从 blog 根目录执行 `source ../artifacts/venvs/inductor-gpu/bin/activate`。单独使用 blog 仓库时，Linux / WSL2 上的 Python 3.12 环境可按以下方式准备：

```bash
python3.12 -m venv examples/pytorch-compiler/inductor/.venv
source examples/pytorch-compiler/inductor/.venv/bin/activate
python -m pip install -r examples/pytorch-compiler/inductor/requirements.txt
```

[依赖文件](../../../../../examples/pytorch-compiler/inductor/requirements.txt)固定 PyTorch `2.14.1+cu126` 和 Triton `3.8.0`，需要支持该运行环境的 NVIDIA GPU 与驱动。实验目录中的 README 说明各脚本用途；同仓库脚本和参考结果在站点构建时作为静态文件发布。
