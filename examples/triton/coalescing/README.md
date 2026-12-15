# Coalesce：离线变换与设备对照

正文见 [Coalesce：把地址连续性变成访存布局](../../../docs/notes/compile/triton/analysis/coalescing.md)。命令从 blog 根目录执行。固定 Triton 3.8.0、源码 `c01b6774b1865984607d89d89d3a10833de92037`，本机环境与构建见[版本基线](../../../docs/notes/compile/triton/guides/version_baseline.md)。

## 1. 观察 Pass 和目标代码

`transpose.mlir` 是原来的单 tile 输入，`mixed_precision.mlir` 对照同方向的 f16/f32 读写。运行：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/observe.py \
  --output examples/triton/runs/coalescing --lower
```

查看 `before.mlir → after.mlir → cleaned.mlir → kernel.ptx.txt`。此步骤不执行 GPU。

## 2. 批量 tile 的机器码与数值

`batched_transpose.mlir` 增加 `program_id*1024`，每个 CTA 转置独立的 32×32 tile，保持原例的地址关系。`measure.py` 构建三个配置：

- `initial`：保持初始布局，跳过 Coalesce。
- `weak_alignment`：输入保证改为 4 B，执行 Coalesce 和布局清理。
- `coalesced`：输入保证 16 B，执行相同两个 Pass。

三者直接从选定 TTGIR 进入 LLVM/NVIDIA 工具链；GPU 实验中的实际输入基址都满足 16 B 对齐。

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/measure.py \
  --mode compile --output examples/triton/runs/coalescing-device
```

各子目录保存前后 IR、PTX、实际 cubin 的 SASS/resource dump，以及 ptxas 资源报告。缓存和 cubin 在输出目录的 `.cache/`。编译目标固定 `sm_89`，可离线执行。

下面命令需要计算能力 8.9 的 NVIDIA GPU：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/measure.py \
  --mode measure --output examples/triton/runs/coalescing-device
```

它先检查 3 个方案、3 种 tile 数、5 个 mask 边界，共 45 组输出及头尾哨兵；再核对计时规模的完整输出。默认输入 2/128 MiB，输出各自同样大小。计时用 CUDA events 包住含 32 次 kernel launch 的 CUDA Graph 重放，结果除以 32；每个规模先交替预热 0.5 秒，再做每组 7 轮、轮换次序，固定复用同一输入输出。第一次编译与图捕获不计入时间。`measure.json` 保留所有样本、设备版本与计时方式。

用 `--sizes-mib 8 64 --rounds 9` 可改变工作集与轮数。保持 GPU 空闲，顺序运行；小差异应对照全部样本和复测结果。

## 3. 单独采集请求、sector 与 DRAM 指标

先完成上一项数值检查，再运行下列命令。需要 Nsight Compute 和当前用户的性能计数器访问权限：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/coalescing/collect_counters.py \
  --output examples/triton/runs/coalescing-device
```

默认两轮，三种方案和两个容量顺序采集。脚本只选择七个指标，原始 CSV 与日志分别保存；`counters.json` 汇总选中指标和确切命令。采集器路径默认 `/usr/local/cuda/bin/ncu`，可用 `--ncu` 指定。

采样设置：`application replay`、`cache-control none`、`clock-control none`；启动 profiler 后，先运行十次预热 kernel，再采一次。NCU 的 `--launch-skip 10 --launch-count 1` 与程序的 ProfilerStart/Stop 范围对应，每次应用重放都会重建相同过程。这保留应用的缓存准备过程；实际命中情况仍由计数给出。时间取第 2 步的独立运行，不取 profiler 内的 duration。

若 Nsight 报权限或指标不可用，保留错误日志，先使用第 2 步的代码与数值观察；不自动修改系统的计数器访问配置。对应 NVML 路径对 WSL 提供回退。

## 4. 用地址枚举核对计数

```bash
python3 examples/triton/coalescing/audit_memory.py \
  --results examples/triton/runs/coalescing-device
```

枚举器逐条生成四个 warp 的读取/写入地址，先验证 tile 完整覆盖，再计算每条请求的 sector 集合；最终对照所有采样的 L1 请求与 sector。L2/DRAM 受缓存状态影响，报告保留实际值。

正文使用的选定产物在 [results/coalescing/device](../results/coalescing/device/README.md)，自己的复测写到 `runs/`。
