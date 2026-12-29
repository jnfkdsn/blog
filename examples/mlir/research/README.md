# 从表示选择到可复核的编译实验

第 66–69 章。使用完整 MLIR 实验包，解压后进入 `examples/mlir/research`。先用 Python 3.10 或更新版本运行下面的命令。所有命令都在本目录运行，不使用 `python -O`。

```bash
python3 check.py
```

先复算四位整数反例和 256 对有符号比较，再以独立求值检查 60 个位置的[决策表](./results/decisions.txt)。最后从 [CPU 进程时间](./results/cpu.txt)、[分段计时](./results/timers.txt)和 [GPU 配对时间](./results/gpu.txt)计算中位数。此入口只用标准库，使用包内记录。下列三个环境可以分开建立。

## 用原生 MLIR 重建程序

沿用[标量工程](../scalar-compiler/analysis/README.md)的 Linux x86-64、LLVM/MLIR 20.1.8、CMake、Ninja 和 C++17 编译器。`LLVM` 指向有 `bin/mlir-opt` 和 `lib/cmake/mlir` 的构建或安装根目录。`paths.py` 会在标量工程的 `runs/analysis` 构建 `course-opt`。保留包中的相对目录。已在同一位置用过其他 LLVM 构建时，另用一份干净工程。

```bash
export LLVM=/path/to/llvm-20.1.8
python3 paths.py --compare
python3 check.py --decisions runs/paths/decisions.txt
python3 impact.py
```

[第一个程序](./paths.py)在 `runs/paths` 保存结果。`--compare` 逐字对照本版选录的输出，若版本或打印形式不同可去掉该选项先查 IR。它有三处可以停下来读。

- 比较 [region.mlir](./region.mlir) 和[分块结果](./results/tiled.mlir)，找出 `if`、外层循环和内层标量运算。`tag-false.mlir` 等输入在运行时生成。`effect.mlir` 另从原始函数改出，观察无人使用的结果和一次保留的存储。
- 在 `source.mlir` 与 `early.mlir` 中找 `@spare_99_100` 和 `@after_99_100`。两处都有外部调用。沿 `return` 反查比较使用了哪个值，再对读 `high-ignore.mlir`、`early-ignore.mlir` 和 `early-facts.mlir`。上游的结果在 `stock.mlir`。表里的 1 要求被返回的 SSA 值定义为真。
- 把 [clip.mlir](./clip.mlir) 交给 `--int-range-optimizations`，保存[实际输出](./results/pair.mlir)，再故意改错一个常量。两个目标都会经过 IR 检查。

`--decisions` 也可以指向自行生成的表。复算器先按输入求值排除不安全的替换，再按路径、上限和阈值核对六种配置各自的决定。只交换 `high-ignore` 列中 `direct_97_100` 和 `direct_97_99` 的两项，机会数与各列总数不变，第二项检查仍会报出位置和列名。可用 `python3 -m unittest test_decisions` 重现。更换算法后若出现 `policy mismatch`，先查新版本怎样获得并使用事实，可能是一次有效改进。

[编辑实验](./impact.py)每次从同一版 12 处比较出发，在三个互不调用的函数组中只改一组。它把被编辑组的决定写回旧表，对照全量重算，保存 `old.mlir`、三份 `*-new.mlir` 与 [impact.txt](./results/impact.txt)。最后一列表示若只更新被编辑函数的结论，还有哪些位置与新鲜求解不符。核对的对象是比较是否已换成真。

### 重新测量编译开销

在 Linux 安装 GNU time，确认有 `/usr/bin/time`。关闭其他重负载，保留原始记录另作比较。

```bash
python3 cost.py
python3 check.py --cpu runs/cost/times.txt --profile runs/cost/timers.txt
```

[脚本](./cost.py)先核对每个函数的返回形式。每个组合一次预热、12 次测量，共 288 次正式进程采样，轮换次序。`wall_ms` 包括启动 GNU time、优化器读写与退出，`peak_KiB` 取它所报告的优化器进程最大驻留集。`reanalyzed` 统计实际提交的函数数。时间不含构造编辑集合和生成输入。

另对 2048 个函数、编辑一个、整份重算的三种配置各做 12 次 `--mlir-timing`。它在工具内部计时，未包含完整的进程生命周期。解析、Pass、输出和其余项目均来自该报告。诊断仍然开启。两款工具、两次采样的计时范围有区别。参照机为 WSL、Ryzen 9 7945HX、Release 构建，关闭 MLIR 多线程。

## 用 xDSL 和 Z3 重建验证条件

验证实验可以独立使用包内的程序对。参考环境为 CPython 3.12.4 和[固定依赖](./requirements.txt)。请把虚拟环境放到工程之外。

```bash
python3.12 -m venv "$HOME/.venvs/mlir-logic"
"$HOME/.venvs/mlir-logic/bin/python" -m pip install -r requirements.txt
"$HOME/.venvs/mlir-logic/bin/python" solve.py
```

若运行过 `paths.py`，可用 `solve.py runs/paths` 检查自己刚生成的两个目标。[solve.py](./solve.py)将查询写入 `runs/proof`，包括 xDSL 的 SMT 方言和对应的 SMT-LIB 文件。先对照 [pair-4.mlir](./results/pair-4.mlir) 和 [strict-4.mlir](./results/strict-4.mlir) 头尾，检查两个程序是否用了同一输入，断言在寻找什么。此处的 SMT IR 使用 xDSL 的语法，无需让上面的 `mlir-opt` 读取。

分别对 4、8 和 32 位检查 `strict`、`relaxed`、`bound`、`too-tight`。前两项对照匹配条件，后两项对照上界承诺。程序对只用四位。求解器给出的赋值不必和[记录](./results/proof.txt)相同，脚本将反例重新代回整数表达式。未识别的谓词应拒绝，超出模型的行为另行研究。

## 用 Triton 对照两个转置实现

在独立 Linux 环境中使用 Triton 3.8.0 的 NVIDIA 后端。可先只安装 `triton==3.8.0` 进行离线编译。设备测量还需与该版本配套的 CUDA PyTorch。随书的[设备记录](./results/device.txt)使用 CPython 3.12、PyTorch 2.14.1+cu126 和 RTX 4060 Laptop GPU，目标固定为 `sm_89`。以下命令用这套环境的 Python。

```bash
python3 tiles.py
# 有匹配的设备和 PyTorch 时继续
python3 tiles.py --device
python3 check.py --gpu runs/tiles/times.txt
```

[tiles.py](./tiles.py)应在独立进程运行。临时替换的只有第二次转置编译时登记 Coalesce 的入口，不修改安装文件。临时缓存隔离，输出在 `runs/tiles`。`row` 是不同下标的对照，只用来读 IR。`normal` 和 `plain` 是同一个转置，两份 TTIR 必须相同。标注中把源文件路径简写为 `tiles.py`。保存的 PTX 截到调试节之前，省去含编译目录的 DWARF 数据。汇编和设备执行用编译器产生的完整版本。

### 一份转置怎样按输入地址选择版本

```bash
python3 alignment.py
# 在 sm_89 设备上再做三组实际调用，无需计时
python3 alignment.py --device
```

[对齐对照](./alignment.py)复用 `tiles.py` 的内核和编译入口。两版都保留 Coalesce 和输出对齐承诺，只有 `normal` 要求输入按 16 字节对齐。先比较 `runs/tiles/{normal,fallback}/kernel.ttir` 的形参属性，再对读 [normal](./results/normal.ttgir) 和 [fallback](./results/fallback.ttgir) 的读布局及[通用版 PTX](./results/fallback.ptx)。`fallback` 与第 68 章关闭 Coalesce 的 `plain` 是两项不同的对照。

[实调记录](./results/alignment.txt)中，起点偏移一项时仍有 1024 个可读元素，真实地址对 16 取余为 4。对齐时额外强制执行一次通用版，三组各核对 33 个有效列数。这个分派由示范程序实现，未调用默认 JIT 的自动选版。请保留地址检查，避免用不满足输入前提的视图启动 `normal`。

### 可选的管线前缀重放

单独下载 Triton 工程的 [observe.py](https://jnfkdsn.github.io/blog/examples/triton/pipelines/observe.py) 到本目录。它不在 MLIR 包内。显式给出两份输入，避免沿用默认的转置样例。这里从已优化的 TTIR 再走一遍 TTIR 管线，另行重放 TTGIR 前缀。

```bash
python3 observe.py --input runs/tiles/row/kernel.ttir --output runs/row-prefix
python3 observe.py --input runs/tiles/normal/kernel.ttir --output runs/transpose-prefix
```

分别读取 `report.json` 的 `prefix`。静态转换数依次为 6、12、12、0 和 6、12、12、1。前缀与完整后端各自执行。

### 设备测量范围

设备运行先对两版检查 33 个合法有效列数。再在列数为 31 时构建两张图，每张回放 128 次内核，预热后按交替先后顺序测 40 对。事件间隔除以 128。换一张卡或改成大量独立块，需要重新编译、核对地址和输出，再单独报告性能。

## 一次独立研究

任选一处你认为可以消掉、记录里却保留的比较。保留能反驳自己解释的程序，给出控制因素、独立参照、最早出现分歧的 IR 和一项换条件后的预测。也可以设计一个能区分布局、掩码或批次影响的设备实验。把观察到的变化和仍不能区分的解释分别写清楚。第 69 章另有独立构造项目，起点是音频窗口的外部约定。
