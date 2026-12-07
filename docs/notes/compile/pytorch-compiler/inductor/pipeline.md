---
order: 0
title: 编译流程与优化位置
updated: 2026-11-29
---

# 编译流程与优化位置

Inductor 把张量计算图逐步变成可以调用的程序。在图上，它能看见算子的数学关系；构造计算与存储表示后，它能选择访问方式和实现；到调度、代码生成与运行集成时，它继续决定怎样组合计算、使用硬件资源并安排存储。

下面先沿处理过程定位主要优化。各机制的讲解、验证和深入方向见[覆盖表](./coverage.md)。实现入口固定到实验环境的 PyTorch commit `5c4886908584029761b579af026dcfb627c84070`。

<a id="map"></a>

## 一、阶段交接与主要选择

```text
Dynamo 捕获的 FX 图
    │
① Pre-grad：利用高层结构改写计算
    ├─ 规范化调用形式，让规则识别等价结构
    ├─ 独立分支批量化，比较打包成本与调用效率
    ├─ split/cat 整理，消除或合并不必要的拆分、拼接
    └─ 高效 Conv–BN 参数变换，减少逐元素归一化工作
    │ 改写后的 FX 图
② AOT 与 joint-graph 处理
    ├─ 函数式化、分解，建立可交给后端的计算图
    ├─ 常量折叠、Attention → SDPA、矩阵尺寸调整
    └─ 训练：估计保存/重算成本，划分前向与反向
    │ 推理图，或分别编译的前向图、反向图
③ Post-grad：整理具体的后端输入图
    ├─ 调整局部性，让生产者靠近消费者
    ├─ 冗余清理及子图替换，维护数值与别名语义
    └─ reinplace，恢复安全的更新并减少复制
    │ FX 图 → fx_graph_transformed.py
④ GraphLowering：构造计算与存储表示
    ├─ 逐元素表达式：内联、物化与表达式切分
    ├─ 视图与布局：索引映射、复制及布局约束
    ├─ 归约：选择是否构造部分结果再汇总
    └─ GEMM/Conv：构造和比较库与模板候选
    │ 计算、buffer、外部调用与模板候选
⑤ Scheduler：形成可执行的组合与顺序
    ├─ 建依赖、初始排序 → ir_pre_fusion.txt
    ├─ 构造候选，比较优先级、合法性与融合收益
    ├─ 纵向/横向融合、循环合并与重排、索引匹配
    ├─ 模板 epilogue 与候选定稿、不同方向归约组合
    └─ 峰值显存调度、最后使用信息 → ir_post_fusion.txt
    │ 有序的调度节点与融合组
⑥ Codegen：把计算体落实为 kernel
    ├─ 迭代映射、分块、索引和 mask
    ├─ 地址化简与公共子表达式消除（CSE）
    ├─ persistent/looped 归约组织
    └─ 生成配置候选，交由编译与计时选择
    │ kernel 源码；同时向 wrapper 发出调用与存储操作
⑦ 存储规划与运行集成
    ├─ buffer 复用、内存池规划 → wrapper 调用代码
    ├─ 编译、装载，复用编译与调优结果
    └─ AOT 调用包装、可选 CUDA Graphs 录制与重放
    │
输入张量 → 可调用程序 → 结果张量
```

这七项是课程的组织单位。wrapper 与 kernel 的生成会相互配合；候选测量可以在编译期间或首次使用时进行。训练的前向图、反向图分别经过 ③—⑦，运行包装负责将它们接回用户的调用。

正文入口：[① Pre-grad](./01_pre_grad.md) → [② AOT](./02_aot_joint.md) → [③ Post-grad](./03_post_grad.md) → [④ GraphLowering](./04_lowering.md) → [⑤ Scheduler](./05_scheduler.md) → [⑥ Kernel 生成](./06_kernel_codegen.md) → [⑦ 存储与运行](./07_memory_runtime.md)。

## 二、FX 图怎样交给后端

`compile_fx` 准备图变换、分解规则、划分函数和后端回调。[Pre-grad](./01_pre_grad.md) 在高层算子仍可辨认时运行配置选中的规则。随后 AOT 整理修改与共享存储关系；需要梯度时，它还追踪联合前反向图。joint-graph 规则改写计算，划分器选择前向需要交给反向的值，后端回调收到相应 FX 图。[编译入口](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L3114)

推理回调也会接入 joint-graph 规则，因此常量或模式改写可以服务推理。后端拿到具体图后执行 Post-grad：先调整局部性，再清理冗余和替换子图，靠后恢复安全的原地更新。计算图仍由 FX 节点和边表示，但它包含的工作及访问顺序已经改变。[联合图规则](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/joint_graph.py#L699) · [Post-grad 规则](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L177)

## 三、计算图怎样成为计算体与调度节点

GraphLowering 按依赖访问 FX 节点。输入变成带有形状和步长的 buffer 表示；算子通过 lowering 注册表找到翻译规则。逐元素规则构造“给定下标如何求值”的计算体。消费者可以接入前一计算体，也可以读取已登记的结果；这时作出内联与物化选择。视图规则构造坐标映射，布局要求决定何时还需复制。归约和矩阵乘则分别构造归约表示、库调用或模板候选。[节点分派](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L1405)

Scheduler 从登记的计算提取读写关系，建立依赖和初始顺序。融合搜索根据共享数据等信息形成候选，检查合法性、后端支持和收益，再选择要合并的计算。循环重排可以让访问关系匹配；模板融合还会改变最终选中的算子实现。随后调度器比较执行顺序，利用 buffer 活跃期估计峰值，并记录最后使用位置。[调度入口](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4256)

## 四、调度节点怎样成为可调用程序

后端接收计算范围与有序节点，把迭代分配到程序实例，生成索引、mask、访存和算术代码。分块与归约组织决定每个实例的工作量；索引化简与 CSE 减少重复计算。生成的启动配置可以进入候选测量，选出适合这一输入和设备的实现。[分块入口](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/simd.py#L4743)

wrapper 同时安排输入、输出、存储和 kernel/库调用。它利用生命周期安排复用，启用内存池规划时继续组织分配。编译设施把源码变成可执行实现，代码缓存和调优缓存保留可复用结果；运行包装处理输入更新、输出别名和训练调用关系，满足条件时通过 CUDA Graphs 重放减少发射开销。[wrapper](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/wrapper.py) · [运行包装](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/output_code.py)

<a id="exports"></a>

## 五、观察点与导出方式

阶段快照显示变化首次出现在哪一段，决策日志和单条规则对照进一步确定原因。文件中也会包含此前阶段决定的结果，例如 `ir_pre_fusion.txt` 已经过 Scheduler 的初始整理。

| 观察位置 | 导出入口 | 主要看到什么 |
|---|---|---|
| Dynamo 与 Pre-grad 入口 | `TORCH_LOGS=graph_code,pre_grad_graphs` | 捕获图和早期图变换的输入 |
| AOT | `aot_joint_graph,aot_graphs` | 联合图与交给后端的图 |
| 后端 FX 图处理 | trace 的 `fx_graph_readable.py`、`fx_graph_runnable.py`、`fx_graph_transformed.py`；`post_grad_graphs` 日志 | 内部编译入口和整理后的 FX 图 |
| Scheduler | trace 的 `ir_pre_fusion.txt`、`ir_post_fusion.txt`；`fusion,schedule` 日志 | 初始节点、组合结果和决策记录 |
| 代码生成 | trace 的 `output_code.py`；`output_code,kernel_code` 日志 | kernel 与宿主调用程序 |
| 运行集成 | `cudagraphs` 日志、profiler 时间线、内存统计 | 捕获与重放、启动间隙、执行和存储开销 |

可以在自己的程序里开启 trace。先定义模型和输入，再调用编译后的函数触发编译：

```python
compiled = torch.compile(model, options={
    "trace.enabled": True,
    "trace.debug_dir": "./compile-debug",
})
result = compiled(*inputs)
```

脚本运行前设置所需的 `TORCH_LOGS` 名称即可增加阶段日志。缓存命中会直接复用产物，观察改写时需要确认本次确实触发编译。现成程序与保存方法见 [U0](./00_observability_and_measurement.md)和[实验入口](./reference_results.md#本地运行与结果保存)。

某个 FX Pass 的前后图可用 `GraphTransformObserver` 或在自定义回调里调用 `gm.print_readable()` 记录。完整编译报告使用 `TORCH_TRACE` 与 `tlparse`。继续研究 Triton 后端时，再导出其 TTIR、TTGIR、LLVM IR、PTX 等阶段产物。[图变换观察器](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/fx/passes/graph_transform_observer.py) · [官方编译诊断说明](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html)

<a id="source"></a>

## 六、沿机制继续展开

[覆盖规划](./coverage.md)按七章列出具体小节及源码入口。GEMM 案例会贯穿图形调整、候选选择、epilogue 和调优；存储案例会连起保存/重算、调度顺序和运行分配。各阶段先解释本地决定，再在贯通案例中验证这些决定组合后的效果。
