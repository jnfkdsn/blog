# Pre-grad 章节实验

配合[第一章正文](../../../../docs/notes/compile/pytorch-compiler/inductor/01_pre_grad.md)使用。输入模型在 `models.py`；`observe.py` 保存真实上游规则的前后 FX 图并核对数值；`benchmark.py` 对选定的前后图使用相同后端设置编译、保存代码并在 GPU 上计时。

## 运行规则实验

在 blog 根目录，使用 PyTorch `2.14.1+cu126` 环境：

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py
```

默认运行 13 组小型 CPU 案例。可在命令末尾只保留正文指定的案例，例如 `split_ordered stage_ordered` 或 `batch_equal batch_mismatch batch_dependent batch_lhs`。

- 每个 `.txt` 包含输入、步骤中间结果和输出 FX 的 `forward`。
- `report.json` 保存版本、节点计数和三组数值检查结果。`changed` 表示 FX 代码文本是否改变，具体计算变化看前后图。
- `--min-branches 5` 使用上游默认的最小组大小；小实验默认设为 2。
- `--out <目录>` 指定保存位置；默认保存到 `runs/<时间戳>/`。

`prepare()` 用 `symbolic_trace` 构造图，并执行小输入取得节点元信息。实验保留 Conv/BN 模块调用；Dynamo 通常会产生另一种函数调用形式。`stage_ordered` 和 `conv_frozen` 调用完整 `pre_grad_passes`，其余案例直接调用所研究的上游规则，以便观察中间变化。BN 元信息执行前后恢复模块状态，数值检查也比较保留的 BN 状态。

## GPU 编译与计时

```bash
python examples/pytorch-compiler/inductor/pre_grad/benchmark.py batch_small batch_large
python examples/pytorch-compiler/inductor/pre_grad/benchmark.py conv_small conv_large split
```

需要可用的 CUDA 设备。每组包含改写前、改写后两份程序；选定的 Pre-grad 规则在后续编译中关闭，后端设置相同。所有版本先核对 eager 与编译结果，再做六轮交替计时。

每轮预热 20 次，CUDA Event 包围 100 次宿主调用，报告每次调用毫秒数及六轮中位数。计时排除首次编译，但包含宿主提交间隙；热缓存、关闭 CUDA Graphs 和 TF32。它用于比较这组程序的调用成本，逐 kernel 的设备执行时间需要 profiler 或另一种测量实验。

每个案例的 `before/after/` 保存五份产物：`fx_graph_readable.py`、`fx_graph_transformed.py`、`ir_pre_fusion.txt`、`ir_post_fusion.txt`、`output_code.py`。`report.json` 记录输入和参数形状、设备、配置、逐轮采样、产物哈希。`trace/` 与 `.cache/` 是本次运行的原始跟踪和编译缓存。

Conv–BN 规则会生成 Inductor 内部函数调用。实验把这个改写结果重新交给 Dynamo，因此用 `torch._dynamo.dont_skip_tracing` 显式允许追踪该函数；正式流水线通常在 Dynamo 之后应用此规则。实验没有修改上游源码。

## 保存的参考结果

- `results/rules/`：13 组真实规则的 FX 对照与三组输入数值检查。
- `results/gpu/`：RTX 4060 Laptop GPU 的五组编译对照、数值检查与六轮计时。
- `results/manifest.json`：执行命令、脚本及上游源码哈希、结果来源与验证范围。

修改模型完成正文任务后，用默认的 `runs/` 保存自己的结果。`results/` 保留作者这次运行的选定证据。原 U1/U2 的案例和学习者实现位于各自目录，与本组实验独立。
