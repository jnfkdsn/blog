# 软件流水：调度、缓冲构造与展开

正文入口：[多缓冲](../../../docs/notes/compile/triton/memory/buffering.md)、[流水调度](../../../docs/notes/compile/triton/scheduling/pipeline_schedule.md)、[流水展开](../../../docs/notes/compile/triton/scheduling/pipeline_expansion.md)。

固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`，目标 sm_89、4 warps。实验计算一个 32×BN 输出块，A 分配为 32×256，B 分配为 256×BN，K 为 0…256；逻辑 K 之外预先补零，循环按 32 个 K 元素处理。默认基地址带 16B 对齐事实，与测试张量的分配相符。

从 blog 根目录运行，使用课程 GPU Python 与[原生 triton-opt](../../../docs/notes/compile/triton/guides/source_build.md)：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/software_pipeline/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --out examples/triton/software_pipeline/runs/main --check
```

去掉 `--check` 只生成编译产物。默认比较四种 `num_stages`；`--stages 3 --bn 64` 是扩大 B 的练习，`--stages 3 --alignment 1` 去掉基指针对齐保证，均配一个独立 `--out` 目录。

| 文件 | 取得方式与用途 |
|---|---|
| ttir.mlir / before.mlir | 实际前端结果及流水之前的 TTGIR；包含 MMA 与循环整理 |
| latency.mlir | AssignLatencies：选 load 并赋予相对延迟 |
| scheduled.mlir | ScheduleLoops：标注 stage/cluster |
| buffered.mlir | test-pipeline-lower-loop：单独调用正式流水中的 lowerLoop，观察分配、视图、copy/wait |
| expanded.mlir | 对 scheduled 运行正式 Pipeline + canonicalize/cse，观察跨轮改写 |
| ttgir.mlir / kernel.ttgir | 完整后端的最终 TTGIR；已继续进行 prefetch 等优化 |
| allocated.mlir / lowered.mlir | 对完整 TTGIR 继续做原生 shared 分配与 LLVM lowering |
| kernel.llir / kernel.ptx | 完整后端实际目标代码 |
| report.json | 配置、shared、指令统计和数值检查参数 |

原生拆分链按固定 sm_89 后端的相关步骤运行；完整后端产物单独保存，避免把阶段观察点混为同一输出。主例中正式编译产生的矩阵结果用于 GPU 测试。

`later_cluster/` 由脚本自动生成：将三阶段的消费 cluster 从 0 改为 3，再执行缓冲构造。它只比较原生结构及 verifier，不进行修改后调度的 GPU 测试。

默认四种深度共 80 组矩阵检查，无对齐事实对照与 BN=64 练习各 20 组。所有数值对照使用 FP64 参考，并检查输出尾部哨兵。这里未做性能计时。选定主例在 [results/software_pipeline](../results/software_pipeline/report.json)，个人复测与修改写入 `runs/`。

## 间接地址依赖

`observe_schedule.py` 先从 `indices[t]` 取得 K 块编号，再加载 A/B。默认比较 2、3、4 阶段，固定索引次序 `[2,0,3,1,7,5,4,6]`，每种配置核对 12 组（循环次数 0、1、2、3、5、8，各两种随机输入）。

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/software_pipeline/observe_schedule.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --out examples/triton/software_pipeline/runs/indirect --check
```

第五阶段练习给同一命令加 `--stages 5` 并换输出目录。先对照 `latency.mlir` 的 load 标记，再看 `scheduled.mlir` 的 stage/cluster。参考结果在 [indirect/report.json](../results/software_pipeline/indirect/report.json)。

## 单独运行原生展开快照

`check_expansion.py` 将选定的 `expanded.mlir` 保存成 `.ttgir` 输入，直接继续 LLVM/PTX 编译，不再运行完整后端中的后续 TTGIR prefetch。这与 `observe.py` 执行完整 kernel 的检查分别记录。

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/software_pipeline/check_expansion.py \
  --input examples/triton/results/software_pipeline \
  --out examples/triton/software_pipeline/runs/expansion \
  --stages 3 --check
```

省略 `--stages` 比较四种深度；省略 `--check` 只编译。`--input` 可指向前面 `observe.py` 的自定义输出目录（此检查器使用 BN=32）。选定的四深度共 80 组结果在 [expansion/report.json](../results/software_pipeline/expansion/report.json)。
