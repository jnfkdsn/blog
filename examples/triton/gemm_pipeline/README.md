# 完整 GEMM 编译观察

Triton 3.8.0，commit c01b6774b1865984607d89d89d3a10833de92037，sm_89。

从工作区根目录、GPU Python 环境运行：

```bash
python blog/examples/triton/gemm_pipeline/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check --bench \
  --out blog/examples/triton/runs/gemm-pipeline
```

## 文件与观察点

- 小例IR固定M64/N128/K128。阶段快照沿相关后端前缀生成；`prefetched.mlir`含Prefetch与canonicalize/CSE清理；`ttgir.mlir`来自完整后端。LLVM/PTX同样来自完整后端。
- `tail/`为M33/N65/K33、32x64/3stage实际完整产物及阶段快照。行跨度改变使async路径未出现。
- `bench/`是M1024/N1024/K512的完整后端产物，资源与小例分开。相同四warp、对应配置；CUDA Graph设备序列计时，复用输入，先编译/核对/预热，六轮交替顺序，每次rep40ms。
- `report.json`保存五种配置各12组GPU测试，共60组；计时另核对四份完整矩阵。小整数FP16输入、FP32输出，与FP64参考精确相等，常规测试含输出哨兵。
- `--configs tile32x64_epilogue --check`单独观察后处理。`--out`将练习结果保存在`blog/examples/triton/gemm_pipeline/runs/`新目录，避免覆盖参考。
- 本实验复用邻近`software_pipeline/observe.py`的原生工具包装，以及`register_pressure/observe.py`的驱动资源查询；均随blog仓库发布。

后处理练习需同步修改kernel和参考式；性能表只比较纯GEMM。任务关键修改留给读者，作者的局部验证保存在站点外。

## SASS、local 访问与占用率对照

`device_study.py` 复用同一个 `matmul` 和四个纯 GEMM 配置，固定 `M=N=1024、K=512`。每次 compile/measure 先检查两个整数随机种子的完整输出及前后保护区。compile 取得真实 SASS、资源及 `ptxas -v` 报告，并核对重汇编结果；measure 独立做 CUDA Graph 交替计时。

从工作区根目录、已激活的 GPU Python 环境依次执行：

```bash
python blog/examples/triton/gemm_pipeline/device_study.py --mode compile

python blog/examples/triton/gemm_pipeline/collect_counters.py

python blog/examples/triton/gemm_pipeline/device_study.py --mode measure
python blog/examples/triton/gemm_pipeline/device_study.py --mode measure --label measure-repeat

python blog/examples/triton/gemm_pipeline/device_study.py \
  --mode measure --repeats 256 --label measure-long
python blog/examples/triton/gemm_pipeline/device_study.py \
  --mode measure --repeats 256 --label measure-long-repeat
```

默认输出为 `examples/triton/runs/gemm-device/`，用 `--output` 指定自己的结果目录。固定设备为 sm_89；需要 CUDA GPU 和可采计数的 Nsight Compute，本次使用 `/usr/local/cuda/bin/ncu` 2024.1.1。脚本不修改设备时钟或功耗。计数与计时依次执行，避免其他计算任务同时占用设备。

- `compile.json`：配置、源文件哈希、数值检查、驱动资源与 SASS 静态指令统计。
- 各配置目录：`ttgir.mlir`、`kernel.llir`、`kernel.ptx`、`kernel.sass.txt`、`resources.txt`、`ptxas.txt`。本地还保存 cubin，发布选定文本。
- `counters.json` 和八份 `ncu-*.csv`：两轮四配置的 local sector、实际 occupancy、就绪 warp 和等待指标；应用重放，每次预热十次后只采下一次。
- 四份 `measure*.json`：每次七轮交替顺序，32/256 次 launch 的两种图长度，共112个样本；CUDA events 计时，重复使用输入和各配置自己的输出。首次半秒交替预热，图捕获/编译/分配均在计时之外。
- [选定设备结果](../results/gemm_pipeline/device/README.md)独立保存于旧 `report.json` 之外。正文同时展示短/长窗口，保留前三组小幅排序变化。

`maxnreg=96` 练习只修改 `CONFIGS` 中纯 GEMM 的第四项及其名称，两个新脚本自动读取前四项。数值参考和计数过程保持；用新的输出目录保存。源 kernel 和已有配置的修改应在练习分支或副本中进行，参考结果保持。
