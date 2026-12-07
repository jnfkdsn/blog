# AOT 到存储与运行：阶段实验

对应 [Inductor 第 ②—⑦ 章](../../../../docs/notes/compile/pytorch-compiler/inductor/index.md)。先读所学小节的机制和预测题，再运行那组对照；正文已经展示关键代码和结果。`results/` 是选定参考快照，`runs/` 保存自己的新运行。

## 运行入口

从 blog 根目录、已激活的课程环境运行。版本为 PyTorch 2.14.1+cu126 / Triton 3.8.0；环境准备见[上级实验说明](../README.md#环境)。

| 脚本 | 输入与设备 | 产生什么 |
|---|---|---|
| [graphs.py](graphs.py) `aot / post / all` | CPU，长度 4 的向量或 4×4 矩阵 | 常量、AOT 前反向、clone、reinplace、局部性和模式规则的真实 FX；数值/梯度报告 |
| [gpu.py](gpu.py) `案例名` | CUDA；默认 GEMM 256² FP16 | Joint 前后图、后端 FX、融合前后 IR、最终代码、计时/分配/profiler 摘要 |
| [codegen.py](codegen.py) `index` | CPU，有限整数范围 | 真实索引化简与枚举等价检查 |
| [codegen.py](codegen.py) `reduction` | CUDA；默认 4096×1000 FP32 | 行归约代码、编译资源、配置候选和实际计时 |
| [attention_axes.py](attention_axes.py) | CUDA，相同 Q/K/V 改变 softmax 轴 | 独立回归记录；当前环境倒数第二轴数值失败，脚本会明确报告 |
| [cache.py](cache.py) | CUDA，四个独立进程 | 冷启动、图缓存命中、底层缓存保留、换形状的报告 |

```bash
python examples/pytorch-compiler/inductor/stages/graphs.py aot
python examples/pytorch-compiler/inductor/stages/graphs.py post
python examples/pytorch-compiler/inductor/stages/codegen.py index
python examples/pytorch-compiler/inductor/stages/codegen.py reduction --cols 3001 --autotune
```

所有脚本均可用 `--out <新目录>` 指定保存位置。修改练习时先复制脚本；`graphs.py` 的 `make_args` 决定输入，`transform` 决定要观察的真实规则，`compare_case` 保留数值及输入修改检查。参考产物用于比较，不需要重新执行生成的 `output_code.py`。

## GPU 对照如何选择

| 章节 | `gpu.py` 案例 | 改变的条件 |
|---|---|---|
| ② Attention | `attention` / `attention_sigmoid` | 沿最后一维 softmax 与逐元素 sigmoid |
| ② padding | `pad_default` / `pad_forced` | 256×255 乘 255×256；默认判断与强制观察补零 |
| ④ 视图和复制 | `view` / `flatten` | 连续 3×4 输入转置，是否继续按逻辑顺序拉平 |
| ④—⑤ GEMM | `gemm_default` / `template_separate` / `template_fused` | 默认库路径、模板拆开、模板 epilogue 融合 |
| ⑤ 峰值调度 | `peak_baseline` / `peak_reorder` | 关闭早期 FX locality 后，再开关 Scheduler 峰值重排 |
| ⑦ 存储 | `reuse` / `no_reuse` / `live` / `pool` | 三次 GEMM 链；复用开关、返回旧结果、combined 内存池 |
| ⑦ 提交 | `reuse` / `cudagraph` | 同一计算，是否捕获/重放 |

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py template_separate
python examples/pytorch-compiler/inductor/stages/gpu.py template_fused
python examples/pytorch-compiler/inductor/stages/gpu.py peak_baseline
python examples/pytorch-compiler/inductor/stages/gpu.py peak_reorder
```

GEMM/存储/峰值案例支持 `--size`；Attention、padding、视图的尺寸在函数参数构造处设置。每次运行只测一种配置，多组 GPU 实验按顺序运行。

模板案例显式在当前进程覆盖小 GPU 的候选门槛，并限定 Triton 后端，展示本机默认不开启的路径；默认库方案单独保留。`pad_forced` 同样用于观察结构，收益与默认选择另作比较。源码文件均由当前安装提供，实验不修改它们。

## 两项局部实现练习

第 ② 章在 `should_save_activation` 中选择需要标记 `MUST_SAVE` 的 sigmoid；第 ⑥ 章在 `persistent_xblocks` 中增加候选。实现位置为 [exercises/local_policies.py](exercises/local_policies.py)，检查与运行入口为 [practice.py](practice.py)。同一文件的两个 TODO 可以分别完成，运行各自任务时不会调用另一个 TODO。

```bash
# 先观察上游默认路径，再运行自己的策略
python examples/pytorch-compiler/inductor/stages/practice.py aot --policy baseline
python examples/pytorch-compiler/inductor/stages/practice.py aot
python examples/pytorch-compiler/inductor/stages/practice.py configs

# GPU 对照顺序运行；两次各有独立缓存
python examples/pytorch-compiler/inductor/stages/practice.py configs --policy baseline --gpu
python examples/pytorch-compiler/inductor/stages/practice.py configs --gpu
```

- AOT 的 `n4/n63/n64` 各保存联合图、前向、反向和最小割的边/权重，并检查三组数值与梯度。后端回调执行捕获到的 FX 函数，这组实验观察的是划分行为。
- 配置任务默认在 CPU 上调用真实的 CUDA 配置启发式，设备信息采用课程 RTX 4060 Laptop 的记录。`--gpu` 再进入完整编译，输出实际设备、候选、资源、数值检查和耗时。
- `report.json` 与代码写入 `stages/runs/` 下独立目录，可用 `--out` 指定其他位置。运行器只在本进程替换候选方法或标记本次联合图，上游安装文件保持原样。
- 需要核对答案时，使用 `--policy reference`，实现位于 [solutions/local_policies.py](solutions/local_policies.py)。默认入口读取练习文件，参考运行不会填入 TODO。

源码判断与两项练习的作者参考结果见 [results/source_decisions/manifest.json](results/source_decisions/manifest.json)。原有完整阶段实验的记录仍由原 manifest 管理。其余章节以源码推演和结果对照为主，正文中的更多输入变体按需要运行。

## 结果与计时口径

- `graphs.py` 直接运行单项上游规则，三组输入检查输出及输入修改；AOT 三例另外检查梯度。它们隔离规则，不包含完整 GPU 编译。
- `gpu.py` 完整编译并对三组数据检查结果；生成报告列出形状、选项、模板门槛覆盖、调度节点和代码。`extern_calls` 只汇总 `extern_kernels` 名称，ATen 的 SDPA 等外部调用需要直接查看代码。
- GPU 调用计时为预热后 `do_bench` 的三轮中位数，L2 flush 开启，包含宿主提交间隙。各案例顺序运行；小差异需要交替多轮复测。
- `codegen.py` 的 `tuning[].candidates[].ms` 来自 autotuner 的候选 kernel 测量，`median_ms_samples` 是选中程序的调用计时。隔离临时缓存、关闭调优结果缓存并采用 Python launcher，便于看到这次选择。1000 列即使开启 max-autotune 也可能只剩一个配置；3001 列参考记录有六个候选。
- `allocator_peak_increment_bytes` 是预热后一次调用的增量 allocated 峰值。CUDA allocator 可能复用刚释放的块；CUDA Graphs 的池已在捕获时准备，增量为零时仍有常驻存储。
- `cache.py` 不导入会关闭 FX 图缓存的公共观察工具；四个新进程共享一个新目录，并分别记录首次同步调用墙钟时间。缓存实验保留 `*.best_config` 的内容，调优命中和图缓存命中应分别识别。

[来源记录](results/manifest.json)列出命令、版本、脚本哈希和每份选定产物的来源。`results/gpu/*/memory.txt` 是实际运行 `memory.log` 的可发布副本。图和代码内的临时缓存路径仅用于追溯该次生成，重新运行从上述脚本进入。
