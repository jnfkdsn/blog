# 观察同一份 GEMM 的两条编译路径

从仓库或[实验包](https://jnfkdsn.github.io/blog/book/labs/#gemm)的 `examples/triton/gemm_pipeline` 目录开始。小例固定 M=64、N=128、K=128，计算块为 32×64，每次沿 K 前进 32。只把流水级数从 1 改为 3。

## 读取已保存的结果

```sh
python3 compare.py
```

这一步只用标准库。先核对 [report.json](../results/gemm_pipeline/report.json) 的配置和两份 TTIR，再打开[一级流水](../results/gemm_pipeline/tile32x64_s1/kernel.ttgir)和[三级流水](../results/gemm_pipeline/tile32x64_s3/kernel.ttgir)。脚本列出异步搬运所在行。三级流水的 TTGIR 里有 6 处，LLVM 内联汇编和 PTX 各有 9 处。沿一处搬运追踪数据宽度、分组和所在循环，不能把不同层的静态条数直接当作执行次数。

## 离线编译

参考环境用 Linux、Python 3.12、Triton 3.8.0，目标 sm_89。在独立环境中安装 `triton==3.8.0`，保留相邻的 [software_pipeline](../software_pipeline/observe.py) 和 [register_pressure](../register_pressure/observe.py) 两个辅助文件。以下命令只编译，不启动 GPU 内核。

```sh
python3 observe.py --configs tile32x64_s1 tile32x64_s3
python3 compare.py ../runs/gemm-pipeline
```

第一条保存正常后端产物。若还想看逐个变换的中间文件，另行构建与[参考版本](https://github.com/triton-lang/triton/tree/c01b6774b1865984607d89d89d3a10833de92037)一致的 `triton-opt`。将 `TRITON_OPT` 设为该可执行文件的路径，另选输出目录。

```sh
python3 observe.py --triton-opt "$TRITON_OPT" --out ../runs/gemm-stages
```

## 运行内核

安装能使用 CUDA 的 PyTorch，用与上面目标匹配的 GPU 执行。`--check` 做数值和保护区检查。`--bench` 另做计时，要求同时开启 `--check`。同一输出目录会更新已有文件，请为每轮测量指定新目录。

```sh
python3 observe.py --check --bench --out ../runs/gemm-checked
```

## 文件与观察点

- 编译时固定 M=64、N=128、K=128。传入 `--triton-opt` 后会额外重放一部分变换，`prefetched.mlir` 包含预取与后续清理。`ttgir.mlir`、LLVM IR 和 PTX 来自完整后端。
- `tail/` 保存 M=33、N=65、K=33 时的 32×64 三级流水产物。行跨度改变，异步路径没有出现。此项需要 `--check`。
- `bench/` 保存 M=N=1024、K=512 的后端产物。四个 warp，计时前先编译、核对和预热。使用 CUDA Graph 计时，复用输入，六轮交替执行，每次 `rep=40` 毫秒。
- 保存的 `report.json` 包含五种配置各 12 组 GPU 测试。计时另核对四份完整矩阵。小整数 FP16 输入、FP32 输出，与 FP64 参考精确相等，常规测试含输出哨兵。自己离线编译时报告的 `tests` 为空。
- `--configs tile32x64_epilogue --check`单独观察后处理。`--out`将练习结果保存在`../runs/`新目录，避免覆盖参考。
- 本实验复用邻近`software_pipeline/observe.py`的原生工具包装，以及`register_pressure/observe.py`的驱动资源查询；均随blog仓库发布。

后处理练习需同步修改kernel和参考式；性能表只比较纯GEMM。任务关键修改留给读者，作者的局部验证保存在站点外。

## SASS、local 访问与占用率对照

`device_study.py` 复用同一个 `matmul` 和四个纯 GEMM 配置，固定 `M=N=1024、K=512`。每次 compile/measure 先检查两个整数随机种子的完整输出及前后保护区。compile 取得真实 SASS、资源及 `ptxas -v` 报告，并核对重汇编结果；measure 独立做 CUDA Graph 交替计时。

在同一目录、激活 GPU 环境后运行。需要在 PATH 中提供 `nvidia-smi`，WSL 也可使用系统附带的路径。若 Nsight Compute 位于其他目录，可在计数命令后加 `--ncu /path/to/ncu`。

```bash
python3 device_study.py --mode compile

python3 collect_counters.py

python3 device_study.py --mode measure
python3 device_study.py --mode measure --label measure-repeat

python3 device_study.py \
  --mode measure --repeats 256 --label measure-long
python3 device_study.py \
  --mode measure --repeats 256 --label measure-long-repeat
```

默认输出为 `examples/triton/runs/gemm-device/`，用 `--output` 指定自己的结果目录。固定设备为 sm_89；需要 CUDA GPU 和可采计数的 Nsight Compute，本次使用 `/usr/local/cuda/bin/ncu` 2024.1.1。脚本不修改设备时钟或功耗。计数与计时依次执行，避免其他计算任务同时占用设备。

- `compile.json`：配置、源文件哈希、数值检查、驱动资源与 SASS 静态指令统计。
- 各配置目录：`ttgir.mlir`、`kernel.llir`、`kernel.ptx`、`kernel.sass.txt`、`resources.txt`、`ptxas.txt`。本地还保存 cubin，发布选定文本。
- `counters.json` 和八份 `ncu-*.csv`：两轮四配置的 local sector、实际 occupancy、就绪 warp 和等待指标；应用重放，每次预热十次后只采下一次。
- 四份 `measure*.json`：每次七轮交替顺序，32/256 次 launch 的两种图长度，共112个样本；CUDA events 计时，重复使用输入和各配置自己的输出。首次半秒交替预热，图捕获/编译/分配均在计时之外。
- [选定设备结果](../results/gemm_pipeline/device/README.md)独立保存于旧 `report.json` 之外。正文同时展示短/长窗口，保留前三组小幅排序变化。

`maxnreg=96` 练习只修改 `CONFIGS` 中纯 GEMM 的第四项及其名称，两个新脚本自动读取前四项。数值参考和计数过程保持；用新的输出目录保存。源 kernel 和已有配置的修改应在练习分支或副本中进行，参考结果保持。
