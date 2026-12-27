# 大模型推理算子与 GPU 优化 · 第 1–42 章

解压后进入 `examples/inference-kernels`。**只想复算正文里的结果，按下表从这个目录启动即可。** 每行的第一条命令只用 Python 3.10 或更高版本的标准库。后两列说明重新采集时可能用到的环境与材料。

| 章节 | 离线复算 | 设备环境 | 另取的材料或工具 |
|---|---|---|---|
| 1–7　GPU 执行 | `python3 trace.py` | `kernels-gpu`、`cuda` | 分析用 Nsight，SmolLM2 对照用 `lm-hf581` 与推理原理包 |
| 8–14　矩阵与融合 | `python3 projection/read.py` | `kernels-gpu`、`cuda` | CUTLASS 对照需源码，真实投影用 `vllm-sync` 和 Qwen3-1.7B |
| 15–23　注意力 | `python3 attention/read.py` | `kernels-gpu`，分页计划用 `pages-gpu` | `bridge.py` 另需推理原理包和相应模型 |
| 24–27　MLA 与稀疏读取 | `python3 history/read.py` | `kernels-gpu` | 首层对照用 DeepSeek-V2-Lite，计划生成用固定 FlashMLA 源码和 `cuda` |
| 28–30　递推 | `python3 scan/read.py` | `kernels-gpu`，Mamba-2 用 `vllm-sync`，FLA 用 `kernels-fla` | FLA 源码，首层对照用 Qwen3.5-2B |
| 31–34　MoE | `python3 moe/read.py` | `vllm-sync`、`cuda` | 选型对照用 DeepGEMM 源码，局部权重对照用语言模型包 |
| 35–39　低精度 | `python3 precision/read.py` | `vllm-sync` | `python3 precision/formats.py` 也只需标准库。模型实验用 Qwen3-1.7B |
| 40–42　换批、硬件与替换 | `python3 capstone/read.py` | `pages-gpu`，离线编译用 `cuda` | 留出与等页数实验无需权重。两轮与整轮对照用推理原理包和 Qwen3-1.7B |

从本目录运行 `python3 ../environments/check.py --profile pages-gpu`，把环境名换成所选项。[环境表](../environments/README.md#kernel-options)列出固定组合。vLLM 和 FLA 分别使用 Transformers 4.57.3 和 5.8.1，请分开安装。下面各节从本目录开始，执行 `cd` 后在相应子目录继续。

两个可选的配套包各自解压即可。让 `XFER` 指向[推理原理包](https://jnfkdsn.github.io/blog/examples/labs/inference.zip)的 `examples/inference-systems/transfer`，保留同级的 `engine`。让 `LM` 指向[语言模型包](https://jnfkdsn.github.io/blog/examples/labs/language-models.zip)的 `examples/language-models/experts`。下文相对路径适用于三个工程位于同一 `examples` 目录的情况。权重需单独准备。

## 第 1–7 章的执行与性能分析

计时和机器码是各自条件下的记录。

```bash
python3 trace.py
python3 layout.py
python3 report.py
python3 report.py results/repeat.json
python3 survey.py --longest
python3 read_occupancy.py
python3 read_submit.py
python3 read_nsys.py
python3 read_counters.py
python3 practice.py
```

- 第 1 章的 `trace.py` 读 `results/first.json`，从两段各自归零的时间线查 40 块和 40+8 块。只收录框架注意力、CUDA 提交、设备内核和同步事件，时间单位为微秒。权重来自 SmolLM2-360M，修订见 source 字段。沿用《大模型推理原理》拆组实验的受控编号序列。历史 2176 加新位置，首层输入固定。采集与结果拼接分开。无须下载模型或安装上一门课。
- 第 2–4 章按顺序看 `rows.cu` 的 serial 与 row_sum，再看 `blocked.py`。`layout.py` 枚举标量指令的地址。可调用 `sectors(97,1,4,1)` 预测只读 97 列时触及多少个扇区。`results/o0_s256_w1_default` 等前缀依次标示起始偏移、行距、warp 数和特化。TTGIR 和 PTX 只将文件定位中的绝对路径改为文件名，`.sass.txt` 为机器指令转储。
- 第 5 章看 `results/native.txt`，五列依次是 warp 数、额外动态共享字节、每线程寄存器、静态共享字节和每 SM 可驻留块数。预留额外字节只查询占用率接口。`results/blocked.txt` 是 Triton 版本的独立输出。
- 第 6–7 章用 `report.py` 对照两个进程的原始样本。每个数组的两个数是每次启动摊到的事件微秒、同步墙钟微秒。内层重复次数见 repeat。copy 和 fma 是两个独立的校准程序。最后一列只计错位慢于对齐的配对数。第一次可以遮住末尾三行，先按 65536 行的结果预测 98304 行。

## 第 8–14 章的矩阵与融合实验

普通电脑进入 `projection` 运行 `python3 read.py`。它列出一个完整解码层的设备记录，尚未按投影筛选。对照 `results/layer.json` 的 `tag` 和 `dims`，找出计算 K 所需的所有内核。`python3 read.py 5 8 4` 显示五块输出各八步分给四个工作块的区间。`python3 read.py check` 复算片段、分段、计数、归一化、并列和抽样。这里不会重做 GPU 计时。

下面的 GPU 命令先按「在 GPU 上重做」一节装好 PyTorch 和 Triton。在 `inference-kernels` 根目录开始。设备要支持所用矩阵指令和异步搬运，实测为 SM89。其他目标调整编译参数并检查生成指令。运行产生的文件都放在本地 `runs`，随包的 `projection/results` 保留不变。

```bash
mkdir -p runs
cd projection
nvcc -std=c++17 -arch=sm_89 -O3 -lineinfo -shared -Xcompiler=-fPIC tiles.cu -o ../runs/tiles.so
python3 multiply.py
python3 multiply.py trace
python3 paired.py 1
python3 paired.py 2
cuobjdump --dump-sass ../runs/tiles.so > ../runs/tiles.sass
cuobjdump -res-usage ../runs/tiles.so
nvcc -std=c++17 -O3 -shared -Xcompiler=-fPIC library.cu -lcublasLt -o ../runs/library.so
python3 choose.py
```

`multiply.py` 依次对照小整数、真实宽度的随机矩阵与分段归约，输出形状统一为 M、N、K，种子 411。`trace` 用 CUPTI 捕获一次未切、切八份和 73 个工作块的时间线。`paired.py` 在独立进程对 33 行输入做交替复测，参数是输出记录编号。`choose.py` 从库取候选，先检查数值，保留首次使用与稳定计时。需要 Toolkit 的 cuBLASLt 开发文件，运行时使用 PyTorch 环境中的 cuBLASLt，本次返回 120604。其他版本及可用工作区可能改变候选和顺序。更换 CUDA 库后要重启进程。

可选的 Nsight Compute 采集按需要选一项，部分指标需要性能计数器权限。区间复放时不采集不支持的 SASS 插桩指标。`scalar-` 前缀只对一个内核做指令计数。重采同名项请换空的输出位置或先移走自己上次的报告。

```bash
python3 sample.py dot block plain pad
python3 sample.py scalar-dot scalar-block scalar-plain scalar-pad
python3 sample.py one two edge
python3 sample.py narrow separate wide reload
```

### 第 11 章的统一选型与留出检验

在 `projection` 运行 `python3 compare.py`，只用标准库读取随书记录。试着先只看 `results/contest_train.json`。`samples_us` 的每个数是四次重放、共 48 次完整投影的单次均值。`graphs` 的每项按顺序保存一个投影内的内核名节选、网格、线程块、每线程寄存器与共享字节。`config` 的各列依次是 ID、tile、分段数、流水级别 ID、归约方案、swizzle、自定义选项和实际工作区字节，准确顺序见 `library.cu`。`selection.json` 是看到 `contest_test.json` 之前按最近行数选定的三项。最后的计数复算按 SM89 的矩阵指令形状进行。

重做设备实验需要上面编好的 `tiles.so` 和 `library.so`，另用 CUTLASS 4.2.1 头文件。本次取自已安装的 `flashinfer-python==0.5.2`，也可将 `INC` 直接设为含 `cutlass/version.h` 的 include 目录。使用同一环境，保持库、工作区和程序版本不变，采集启动轨迹需要 CUPTI。两条选型命令在新进程分别运行。

```bash
INC=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("flashinfer").origin).parent/"data/cutlass/include")')
nvcc -std=c++17 -arch=sm_89 -O3 -lineinfo -shared -Xcompiler=-fPIC -I"$INC" cutlass.cu -o ../runs/cutlass.so
python3 contest.py train
python3 contest.py test
```

若有 Nsight Compute 权限，可在同一目录运行 `python3 contest_counts.py`，再用 `python3 compare.py ../runs` 连同本次计数复算。`--read` 只让采集脚本重读已有的本地报告。每份报告覆盖一张 12 次投影的图。图录制和预热都在区间外。其他设备或库版本可能改变推荐项，若新形状缺少封存的序号，程序报告该项不可用。

`results/g1-64.ttgir` 与 `results/writeback.txt` 对应 64 行、`g1` 的矩阵布局和写回指令，后者同时保留自写双缓冲的标量写。要核对加载一侧，可在 `projection` 运行 `python3 pitch.py`。它在临时目录分别把共享行距改成 16、24、32、40，复用先前编译的 `library.so`、`cutlass.so`，为 SM89 重编 `tiles.cu` 副本，分别采集同一份双缓冲投影图。脚本复用 `../runs/pitch-*.ncu-rep`，换设备或改代码后请移走旧报告。`python3 compare.py` 会从随书的 `results/pitch.json` 恢复每请求扇区数与共享加载冲突。硬件计数不构成时长排名。

### 从 Qwen3-1.7B 实际权重取得输入

继续在 `projection` 目录。可直接复用推理原理实验中相同版本的 `Q3` 路径。否则在本地准备模型文件，权重和完整轨迹不随包分发。采集使用 Transformers 4.57.3、BF16、SDPA、单卡，19 个固定编号见 `layer.py`。权重与运行空间需要数 GiB 空闲显存。仅复算已有结果无需下载。

```bash
python3 -m pip install transformers==4.57.3 safetensors==0.7.0
export Q3="$HOME/models/Qwen3-1.7B"
hf download Qwen/Qwen3-1.7B config.json model.safetensors.index.json \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir "$Q3"
python3 layer.py
python3 fuse.py
python3 history.py
python3 vocab.py
cd ..
```

`layer.py` 用真实模型首层的实参重放并核对输出。设备轨迹从算子关联号匹配 CPU 标记，若环境无法采集形状或关联，先用已附数据。`fuse.py` 先测规则输入与极宽行，再检查真实残差和门控。`history.py` 从真实投影组成非连续视图，对比后继查询并改变浮点收缩设置。`vocab.py` 用 28 层计算出的隐藏状态给两个目标计分，另在计时外导出分数检查分片统计和前五名。独立实践需要自己实现新的预测行选择和跨页输入。

`paired.py` 另按每档 20 组交替提交，在 `groups` 保存每组四段的单次均值和差值。`common.py` 的每个 `samples_us` 元素是一轮连续调用的平均微秒数。预热后打乱每轮各方案的先后次序，除统一选型的 15 轮外，常规投影报告九轮中位数。CUDA 事件之间可能包含主机提交不及时的空隙。`schedule.json` 与 `layer.json` 的时间取自各自带采集器的单次轨迹，不能拼成同一次执行。`counters.json` 中除 `scalar-*` 外都是 32 次调用的总数。`instructions.txt` 为本机编译结果节选。更换模型或工具链后不要把这些编号、误差和时间当成自动验收阈值。

## 第 15–23 章的注意力实验

以下命令从 `examples/inference-kernels` 开始。所有随书样本保存在 `attention/results`。标准库即可运行首组四条命令。第一条从单个位置的统计量开始，独立复算空段、含 129 个键的尾块、矩阵指令数量、六组分派结果与三组掩码。后三条按 A、B 新增行数和固定每段页数推导普通 FA2 计划，按本机版本计算打包高度。`order.json` 是 `pool.py` 的 CPU 生成器用种子 912 对 257 张页重排后的顺序，复算从逻辑位置正向枚举，与设备的逆表独立。

```bash
python3 attention/read.py
python3 attention/read.py 1 3 49
python3 attention/read.py 3 1 49
python3 attention/read.py 9 1 49
```

### 从生成代码复算工作量

`attention/results/compilation.json` 把输入形状和编译配置对应到文件。两份 `prefill-*.ttgir` 保留完整 IR，仅将绝对路径换成相对路径。`prefill-*.sass.txt` 保留 cuobjdump 给出的地址和相关指令，地址跳跃处省略其他操作。`flex-loop.txt` 节选窗口 385 的 Inductor 前向，保留原行号及许可。`flex.sass.txt` 另列两种窗口的加载、矩阵运算与关键跳转。配合 `python3 attention/read.py` 可以从 `#mma` 的布局、静态指令与块列表逐步核对实际动态计数。

`python3 attention/handoff.py` 用有理数计算三块键值，分别检查正确校正、延迟校正与漏掉最后一段。它只检查第 18 章的数学依赖，无需 Blackwell。`python3 attention/simplify.py` 对照随书预测器和整数程序。加 `--time` 时另测 11 轮本地 CPU 选择，写出 `runs/selector_cpu.json`。

### 无需模型的设备实验

作者用 RTX 4060 Laptop 8 GiB、24 SM、PyTorch 2.9.0+cu126、Triton 3.5.0、Python 3.12。用本课的 GPU 环境，拟合另需 NumPy。采集启动需要 CUPTI。先退出其他占用大量显存或性能分析器的程序。实验在单卡上分别运行，每条命令是独立进程，生成的原始结果放进 `examples/inference-kernels/runs`，不会覆盖随书的 `attention/results`。

```bash
cd attention
python3 forward.py
python3 paged.py
python3 flex.py
```

- `forward.py` 对照 FP64，有负的查询起点、GQA、极端分数、单键末段和空段。写出本机 cubin。若已安装 CUDA 工具和有计数权限，可另跑 `python3 observe.py`。本次用 Nsight Compute 2024.1.1 的应用区间复放，比较完整扫描、跳过未来块和显式分数。报告同名时请把旧的三份 `attn-*.ncu-rep` 移到自己的记录目录，或用 `python3 observe.py --read` 重新读取。机器码计数和 `read.py` 的推算针对随书版本。
- `paged.py` 先验证带毒页池的两种寻址，再比较预收集、临时收集与直接页访问。`flex.py` 用同一个 `Pool` 生成规则输入，先分别计时第一次调用，随后运行无采集器的普通调用。需要 `torch.compile` 和本机可写的编译缓存。生成文件中的 `BLOCK_M`、`BLOCK_N` 与掩码中的 `BLOCK_SIZE` 分别描述计算块和稀疏索引块。若同名缓存已热，首次调用时间会变。
- `plan.py` 还需要 `flashinfer-python==0.5.2`、可加载的 FA2 扩展或匹配的 CUDA 构建环境。执行 `python3 plan.py` 和 `python3 plan.py --wide` 分别验证四行与 9+1 行。程序会在 `../runs` 生成安装包的计划方法副本和差异，保持安装目录不动。实验版只修改普通模式的自动选择。读取私有工作区字段和六项图容量的断言限本版本和 24 SM。换环境请先看 `results/plan.json`，重新核对布局与网格后再改探针。

可选的 `python3 flex_counts.py` 在窗口 385 的两种布局和打散窗口 129 上各做一次 Nsight Compute 区间采集。每份覆盖热身后的八次前向，排除编译、整理输入和建表。输出 `../runs/flex_counts.json`。`--read` 可重读本地报告。若想检查自己生成的模板，执行前把 `TORCHINDUCTOR_CACHE_DIR` 和 `TRITON_CACHE_DIR` 各指到新的空目录。

### 选择段数的独立试验

以下仍在 `attention`，适用于上面这张 24 SM 设备与固定头形状，支持 CUDA 图重放、PyTorch Flash SDPA 和 profiler。最少预留 1600 MiB 空闲显存。工作区预算只限制单个方案的局部状态，程序另持有输入、参照、其他候选与捕获图。

```bash
python3 sweep.py train
python3 policy.py ../runs/train.json --freeze
python3 sweep.py test
python3 cost.py
```

先在训练形状上拟合，把预测写到 `../runs/frozen.json`，再读另六组的时间。`us` 是第一次挑选对手的样本，`fresh` 是选定后的复测，单位 µs。`actual`、`lib` 和 `launch` 中 profiler 的 `time` 只用于查看该次采集中的执行，不能和普通计时混用。`cost.py` 在普通调用中加入选择开销。可在不重跑设备的情况下用 `python3 policy.py results/train.json` 由发布的样本重新拟合。另行运行 `python3 repeat.py` 会固定**随书**的策略和参考候选，假设相同软件与设备能复现源数据和误差，不会读取你新训练的策略。这六组已用于讲解，自己改策略后请另留输入检验。

复现整数化那一节请单独运行 `python3 cost.py --integer`。这个模式固定读取 `attention/results/frozen.json`，不套用新拟合的系数。每次实测写 `../runs/dispatch.json`，第二次执行前先另存前一次的结果。随书的 `dispatch.json` 和 `dispatch_repeat.json` 为两次独立进程，每项有 13 个单次均值，每个均值覆盖连续 32 次含选择的普通调用及末尾同步。

在 `attention` 执行 `python3 sensitivity.py` 可用 NumPy 重做 16 次删去一组训练形状的拟合。用的是随书原始时间，结果落在 `../runs/sensitivity.json`。对照 `results/sensitivity.json` 的 `removed`、`small` 与 `picks`，分别看去掉的形状、两条请求 65 个键的选择、六组较长输入的选择。此处不把重新拟合的系数送入整数规则。

### 接入模型和上一门课的分页引擎

仍在 `attention`。Qwen3 用本手册前面同一份本地 `Q3` 目录。SmolLM2 的 `SMOL_DIR` 和推理原理工程见下方的注意力对照。只运行 `paged.py --model` 时不必下载另一门课。两种模型均用 BF16，注意力实验采集时 Transformers 为 4.57.3，FlashInfer 为 0.5.2。以下假设两份工程在同一个 `examples` 下，模型变量指向绝对路径。

```bash
export XFER="$(realpath ../../inference-systems/transfer)"
export SMOL="$SMOL_DIR"
python3 paged.py --model
python3 sweep.py real
python3 sweep.py real --audit
python3 bridge.py smol
python3 bridge.py qwen
python3 bridge.py qwen --cross
cd ..
```

`sweep.py real` 只分析真实模型第 0 层的前七条，`--audit` 单独核对重放的中间状态和网格，`bridge.py smol` 对照八条与拆成两组四条，`bridge.py qwen` 实际替换 28 层读取，`--cross` 交叉选用前后两轮的自动与修改计划。桥接程序同时导入推理原理的分页和连续引擎，需准备两个模块的依赖。SmolLM2 实验最多要求启动时有 3500 MiB 空闲显存，Qwen3 完整替换预检为 5500 MiB。阈值是本机实验留量，模型分片、运行时和设备不同会改变峰值。所有输入均为教学构造，不作为自然语言质量评测。

## 第 24–27 章的 MLA、稀疏读取与状态更新

从 `examples/inference-kernels` 开始。本专题的设备记录可在没有 GPU 时逐项检查。下面这些命令只依赖 Python 标准库。

```bash
cd history
python3 read.py
python3 plan.py
python3 selection.py
python3 window.py
python3 rolling.py
```

`read.py` 从 `results` 的计时样本取中位数，再从 PTX、SASS 和 Nsight Compute 计数复算矩阵工作。观察 16×16 的 1,703,936 与 16×32 的 1,114,112。文件名中的 `g16b32` 表示头组高度为 16，键块宽度为 32，`.ttgir` 为去除本地路径的编译产物，对应的同名 `.txt` 保留 cubin 摘要和全部静态矩阵指令。`finish8.ttgir` 对应八段合并，`loads.txt` 是主内核和合并内核的全局加载指令，配合 `read.py` 可复算每一项的加载扇区。`plan.py` 输出两套调度的边界和前缀和。`selection.py` 保留位置选择的同分约定。`window.py` 枚举先覆盖再读时会缺失的旧行。`rolling.py` 比较逐通道在线归约和按组重算，故意丢弃的一组贡献会在位置 11 才暴露。独立实践另建自己的程序。

### 不同精度下的数学参照

下面两条需 PyTorch，作者用 2.9.0。`routes.py` 默认用小矩阵。`packed.py` 在 CPU 对有限输入编码 FP8、FP4 两种行，再逐字节恢复，验证双缓存与一次归一化。第一行输出给出了布局混用的反例。同一页数据里的 448 会被读成 56。数值见 `results/packed.txt`。不需要安装 FlashMLA。

```bash
python3 routes.py
python3 packed.py
```

首层权重实验需要 [DeepSeek-V2-Lite 固定版本](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/tree/604d5664dddd88a0433dbae533b7fe9472482de0)的 `model-00001-of-000004.safetensors`。`--lite` 可传本地分片文件，也可指向做模型课实验时留下的三段 `v2-*.bin` 目录。脚本按字节偏移读取，检查 SHA-256，不自动下载。仅复算 CPU 双精度时省略 `--gpu`。完整模型、其他层和权重均不随包提供。

### GPU 与采集

沿用本课 `kernels-gpu` 环境，作者用 RTX 4060 Laptop 8 GiB、Triton 3.5.0、PyTorch 2.9.0+cu126。建议至少留 3.2 GiB 空闲。新结果另存，保留随书 `results`。`gather.py` 输入为合成的 128 头查询、32,768 项历史和 2,048 项入选表。`footprint.py` 冻结同一份选择，改变排序、预搬运和每块形状。`pool.py` 测非重叠逐通道归约，不含投影和完整模型。每种程序都检查结果，时间未承诺跨设备重现。

```bash
mkdir -p ../runs/history
python3 routes.py --lite "$LITE" --gpu > ../runs/history/routes.json
python3 gather.py > ../runs/history/gather.json
python3 footprint.py > ../runs/history/footprint.json
python3 pool.py > ../runs/history/pool.json
python3 footprint.py --ncu ../runs/history/profile
```

先让 `LITE` 指向上述文件或范围目录，没有权重时跳过第一项设备测量。最后一条需 Nsight Compute 与设备计数权限，测八次完整读取，不含选取、排序或复制。用空目录收集，`--ncu 目录 --read` 可重读已有报告。每个 case 用预热后的范围重放，未锁频或清缓存。`timing.py` 单独测图重放。若改动编译参数，核对本机实际共享内存上限再运行。这里的 Triton 实验不会调用 FlashMLA 的专用前向。

### 可选的 FlashMLA 计划生成实验

下载 [旧版稠密计划源码](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu)与[新版稀疏计划源码](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu)的原始 .cu 文本，分别存放在自己的两个文件里。命令按稠密、稀疏的次序接收文件路径。

```bash
python3 meta_device.py /path/to/dense.cu /path/to/sparse.cu
```

程序核对调度函数文本摘要，在临时目录内用 nvcc 重新编译调度函数。使用独立参数和取整、断言、选举实现，移除线程块簇启动限制，输入人为指定的分区数。检查两个计划中有工作的记录，忽略对齐填充。作者以 CUDA Toolkit 12.4 在 SM89 上核对，结果见 `results/meta.txt`。没有运行 SM90a 或 SM100f 专用注意力。

## 第 28–30 章的递推、扫描与分块前向

以下从 `examples/inference-kernels` 进入 `scan`，各组命令都在 `scan` 执行。用前两条 Python 命令可在无 GPU、无第三方依赖的环境下复核分段和采集结果。

```bash
cd scan
python3 tree.py
python3 read.py
python3 -m pip install numpy==2.2.6
python3 ssd.py
python3 delta.py
```

- `tree.py` 按整数验证上扫和下扫。`read.py` 从 `results` 中的两进程、每进程 15 轮样本复算中位数，检查扫描计数、三种切分的索引和恢复结果。
- `ssd.py` 用单头双精度比较整条递推与分块输出。还会打印两个故意保留的错误，尾部衰减补零和中断时丢掉卷积历史。`delta.py` 逐步更新、直接解方程与分块逆三路比较，并演示很小的非零门和精确零门。
- 下面三组设备实验按需选择。`device.py` 复用相邻目录 `history/timing.py`，保留工程结构。作者用 Python 3.12、RTX 4060 Laptop 8 GiB、PyTorch 2.9.0+cu126 和 Triton 3.5.0，建议预留至少 4 GiB 空闲显存和 4 GiB 可用内存。程序先检查各自的最低余量。把新结果写入 `../runs/scan`，避免覆盖书中数据。

### Triton 跨块扫描与计数

在下文的 `kernels-gpu` 环境额外安装 NumPy。第一条设备命令比较同一初态和所有边界状态，计时每轮重放八次。第二条需要 Nsight Compute 和计数器权限，使用全新的输出目录。只有分析器可用时才执行。

```bash
mkdir -p ../runs/scan
python3 scan_device.py > ../runs/scan/scan.json
python3 scan_device.py --ncu ../runs/scan/profile
```

`results/counters.json` 按每个范围八次三内核调用保存。导入已有报告时用 `python3 scan_device.py --ncu ../runs/scan/profile --read`。时间与计数分开采集。`results/loads.txt` 摘出本轮编译的 PTX，与 `read.py` 中的扇区推导配合使用。

### vLLM 的 Mamba-2 算子

使用独立的 `vllm-sync` 环境。沿用推理原理的固定依赖。无需启动服务或下载模型。

```bash
python3 -m venv ../runs/ssd-env
source ../runs/ssd-env/bin/activate
python3 -m pip install torch==2.9.0+cu126 torchvision==0.24.0+cu126 torchaudio==2.9.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install vllm==0.11.2 transformers==4.57.3 tokenizers==0.22.2 numpy==2.2.6 huggingface-hub==0.36.2
python3 -m pip check
mkdir -p ../runs/scan
export VLLM_LOGGING_STREAM=ext://sys.stderr
python3 ssd_device.py > ../runs/scan/ssd.json
python3 cuts.py > ../runs/scan/cuts.json
deactivate
```

`ssd_device.py` 按辅助函数计算拼接网格，单独记录空请求的元数据。`cuts.py` 保持元素和初态不变，另按服务端构造器的切分逻辑生成两张表。只运行算子及末态选择，计时中不含 Python 制表。每条请求的下一步另用双精度公式计算。

### FLA 和 Qwen3.5 首层

使用另一个干净的环境。将 [FLA 的固定源码](https://github.com/fla-org/flash-linear-attention/tree/7927d2690c6280ebaec1fe1213c1343cae271b3b)放到单独目录，`FLA` 指向包含 `fla` 子目录的源码根。此处用目录导入 Python 与 Triton 实现，不需要其可选 C++ 扩展。首次运行会进行编译和参数选择。

```bash
python3 -m venv ../runs/fla-env
source ../runs/fla-env/bin/activate
python3 -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install triton==3.5.0 transformers==5.8.1 numpy==2.2.6 einops==0.8.2 packaging==26.2 tokenizers==0.22.2 safetensors==0.7.0 huggingface-hub==1.14.0
python3 ../../environments/check.py --profile kernels-fla
mkdir -p ../runs/scan
PYTHONPATH="$FLA" python3 fla_device.py > ../runs/scan/fla.json
PYTHONPATH="$FLA" python3 trace.py > ../runs/scan/trace.json
```

`fla_device.py` 验证六个块入口、请求隔离、后继、布局和私有状态覆盖，再比较融合路径与两种块长。`trace.py` 记录固定输入预热后的 Triton 内核名，并在 Triton 3.5.0 的 `CompiledKernel.launch_metadata` 处通过 Python 剖析接口读出网格。另测强有限衰减。两份程序都不需要权重。

若需第二批样本，在各自的环境中使用新的输出名，例如 `PYTHONPATH="$FLA" python3 fla_device.py > ../runs/scan/fla-again.json`。另三组对应 `scan-again.json`、`ssd-again.json` 和 `cuts-again.json`。`python3 read.py ../runs/scan/fla.json ../runs/scan/fla-again.json` 可复核指定文件中的计时，打印中位数、最小值和最大值。不带参数时读取随书记录。`results/ssd-first.json` 另存增加输出副本核对以前两次交错计时的原始样本。

可选的 `qwen.py` 使用 [Qwen3.5-2B 快照](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)。将 `Q35` 指向包含 `config.json`、`tokenizer.json` 和 `model.safetensors-00001-of-00001.safetensors` 的本地目录。权重不随书分发。

```bash
PYTHONPATH="$FLA" python3 qwen.py "$Q35" > ../runs/scan/qwen.json
deactivate
```

脚本主动指定卷积和归一化实现，分别装入 FLA 与 Transformers 的 PyTorch 递推函数，不依赖模型的自动路径探测。即使未安装快速卷积扩展，也能做此对照。输入为已知文本的前 133 个编号，比较第一层混合模块的输出和缓存，不生成文本。阶段实践另写程序，保留随书参照的独立性。

## 第 31–34 章的分派、调度与专家计算

先进入 `moe`。标准库即可跑前四项。`read.py` 默认读 `results`，复核分派归属、GPU 任务号、分组布局、指令总数和时间中位数。输出中 `model` 行依次为预期行数、块高、簇的两个维度、L1 周期、L2 周期和评分。`upstream.txt` 中 `count` 行依次记录分布、块高、任务数、参与计算的 64 行分片数和满足多播条件的任务数。`cfg` 给出最终选择，`cost` 还包括落选和同分的候选。`workers.json` 的每条记录由 `[工作者, SM, 本批首项, 开始, 结束]` 构成，单位纳秒，数组位置就是任务号。`layer.json` 的时间都是每次重放的微秒。`-again` 表示独立进程重测。

```bash
cd moe
python3 route.py
python3 schedule.py
python3 arrival.py
python3 read.py
```

第 32 章还可从 blog 仓库的 `examples/inference-kernels/moe` 执行 `python3 schedule.py ../../inference-systems/results/online/routes.json`。分别下载实验包时，传入《大模型推理原理》包中同名文件的实际路径。这里只用 Qwen3-30B-A3B 的既有路由重新分组，不运行模型。

### 在 CPU 上复核 DeepGEMM 的选型和任务映射

先看 `results/upstream.txt`。`count` 的最后两列为调度器的任务数和其中有效的 64 行矩阵片段数，`cfg` 各列为预期行数、块 M/N/K、簇 M/N、级数、预计轮数、模型评分。后面为布局、任务号、工作者、行块、列块、激活行、权重行及第 0、64 行的有效性。标成 `bad` 的六项来自把普通前缀和误传给对齐终点接口的反例，仅在主机上复算。如果需要从原始源码重新生成，使用可信的固定版本和支持 C++20 的 g++。脚本检查六个文件的摘要，去掉头部依赖，在临时目录编译主机适配程序。运行的是选型和整数映射，未模拟专用矩阵指令。

```bash
mkdir -p ../runs/moe
rev=09e7d8e7edfb12b84042526bff814844b2c1dbbf
curl -fL "https://codeload.github.com/deepseek-ai/DeepGEMM/tar.gz/$rev" -o ../runs/moe/dg.tar.gz
tar -xzf ../runs/moe/dg.tar.gz -C ../runs/moe
python3 upstream.py "../runs/moe/DeepGEMM-$rev" > ../runs/moe/upstream.txt
diff results/upstream.txt ../runs/moe/upstream.txt
```

### 在 GPU 上复做

沿用上面 vLLM 的 Mamba-2 实验环境，使用 Python 3.12、PyTorch 2.9.0+cu126、Triton 3.5.0、vLLM 0.11.2。下列命令从 `moe` 运行。本次 RTX 4060 Laptop（SM89），nvcc 12.4，Nsight Compute 2024.1.1。自编 CUDA 动态库须与当前设备和运行时相容。FP8 实验需要支持对应的 E4M3 矩阵指令。各程序有独立的显存预检，整层程序建议先留出 1.5 GiB 以上空闲。没有计数权限也能使用随包报告摘要。

```bash
mkdir -p ../runs/moe
export VLLM_LOGGING_STREAM=ext://sys.stderr
nvcc group.cu -O3 -arch=sm_89 -std=c++17 -Xcompiler=-fPIC --shared -o ../runs/moe/group.so
python3 workers.py ../runs/moe/group.so > ../runs/moe/workers.json
python3 scaled.py > ../runs/moe/scaled.json
python3 layer.py > ../runs/moe/layer.json
python3 fixed.py > ../runs/moe/fixed.json
python3 fixed.py > ../runs/moe/fixed-again.json
python3 counters.py --ncu ../runs/moe/ncu
python3 counters.py --ncu ../runs/moe/ncu --library
```

`workers.py` 先核对每项 CUDA 任务，关闭记录后在各布局之间交错计时。`scaled.py` 用两组尺度比较正确和错误的 FP8 累加。`layer.py` 含手写和 vLLM 的路由分支，使用合成输入。`counters.py` 只采集第一遍矩阵乘法。默认重放手写间接路径，`--library` 改为复用 vLLM 第一次投影的实际参数。每种实现三个独立范围，各八次。`read.py` 中的网格、块高与指令数检查针对随书 SM89 和这一版库配置。`results/instructions.txt` 是该机 `cuobjdump --dump-sass` 的静态节选。重测用新目录。选 `--read` 可从已有报告重新导出，`--case` 单独指定采集项时，其他报告应已位于同一目录。

`fixed.py` 沿用 `layer.py` 的手写矩阵内核。在每个进程内先生成表，再让四条路径复用相同的表、激活输入和权重。`capacity`、`aligned_clear`、`aligned` 依次控制处理上界和清零，`indirect` 按分派号读写。可直接在 `fixed.json` 中查 `order` 和各轮样本。两个进程分别制表，不能假定专家内部顺序相同。

### 可选的 Qwen3.6 真实模型对照

这一项复用《Transformer 与现代语言模型》实验包的 `examples/language-models/experts`。在同一个 blog 检出中可直接使用下列相对路径。若分别下载实验包，将 `LM` 改成另一份实验解压后的对应目录。准备命令读取固定版本的 40 段权重（约 119 MiB），缓存放在实验目录外。已有相同缓存可跳过第一条 Python 命令。`qwen.py` 只读本地，核对哈希、两行选择、两次实际调用和残差输出。

```bash
LM=../../language-models/experts
CACHE="$HOME/.cache/lm-experts"
python3 "$LM/weights.py" q "$CACHE"
python3 qwen.py "$LM" "$CACHE" > ../runs/moe/qwen.json
```

使用固定的两条提示，按全部 256 位候选计算分数。只有入选的八位和共享专家备有权重。若选择变化，程序会停止，不能借用别人的切片。`results/qwen.json` 的 `ownership` 下，`term_rel` 保存每条分派相对 FP32 的误差，`fp32_swaps` 记录交换系数或未加权输出的独立对照。`zero_one` 固定下投影的输入和表，逐个系数置零，不做归一化。`changed` 和 `rows` 是实际发生变化的分派与输出行。`delta_rel` 比较相减后的两份合并输出之差与该项 FP32 贡献，包含两次合并的舍入。`crossed` 故意交换两个输入系数，再按原始输入编号做同样干预。结果用于核对数值和索引，不包含服务或通信时间。有限工作区的分段执行由读者另行设计。

## 第 35–39 章的低精度投影、历史与模型质量

从实验包的 `examples/inference-kernels` 进入 `precision`。只复算记录时，无需 GPU、模型和第三方包。

```bash
cd precision
python3 formats.py
python3 read.py
```

`formats.py` 穷举 Marlin 字内取数、校验尺度位置与四位舍入。`read.py` 读取随包 `results`，从各轮样本算中位时间、八次调用的区间计数和实际路径偏差，并逐题比较原模型与各改动版本。`instructions.txt` 节选编译产物中的矩阵指令，`layouts.txt` 保留分数和读值归约的线程布局。`results/quality.json` 的 `activation`、`axes`、`singles`、`batches`、`free` 分别对应通道缩放、键值分组、单层替换、提示逐题结果与自由生成。没有保存完整词表或模型权重。图中的数字可由这些记录重算。

### 逐步追加和设备对照

仍在 `precision`。`python3 append.py` 只需 CPU 和 PyTorch，逐步核对 131 次更新。从左到右打印长度、已压缩键和值的行数、残留键和值的行数、本次新增的键块与值行、有效数据字节和假设分页后的预留字节。`history.py` 提供独立的整段分组参照。

设备采集沿用前面 Mamba-2 小节的 Python 3.12、PyTorch 2.9.0+cu126、Triton 3.5.0、vLLM 0.11.2 和 Transformers 4.57.3 环境。投影和块缩放的分派、核对及指令针对 SM89。重做前请先检查设备，计数需要 Nsight Compute 的权限，反汇编需要 CUDA Toolkit 的 `cuobjdump`。每次计数使用新目录。以下假设已经激活环境。

```bash
export VLLM_LOGGING_STREAM=ext://sys.stderr
export DUMP_LAYOUT="$PWD/../runs/precision"
mkdir -p "$DUMP_LAYOUT"
python3 append.py > "$DUMP_LAYOUT/append.txt"
for label in "" "-again"; do
  for src in linear buffers reuse decode; do
    python3 "$src.py" > "$DUMP_LAYOUT/$src$label.json" || exit 1
  done
done
python3 blocks.py > "$DUMP_LAYOUT/blocks.json"
python3 edges.py > "$DUMP_LAYOUT/edges.json"
python3 inspect_layout.py "$DUMP_LAYOUT"
python3 counters.py "$DUMP_LAYOUT/ncu"
```

`linear.py` 在 8 种行数下交错计时，含实际 Marlin、CUTLASS 和非对齐列数的 Triton 回退。`reuse.py` 连做六次投影，`buffers.py` 再单独控制压缩权重副本和还原缓冲的复用。两者记录的是六次总时间，`read.py` 用 `projections` 折算。`counters.py` 每个采集范围含八次调用，可用 `--read` 从同一目录的已有报告重新导出。`decode.py` 分别比较查询原历史、读预先还原的历史、逐次展开及两种融合路径。`blocks.py` 对 NVFP4 只验证编码和尺度地址。`edges.py` 有意绕过常规指数检查，实测共享指数 0、1、2 的读取，并复现 FP16 端点还原溢出。`inspect_layout.py` 读取前两项设备实验导出的 TTGIR、PTX 和二进制。

### 在 Qwen3-1.7B 上重新测量

沿用前面下载的同一版本，并补齐分词器。`Q3` 指向本地模型根目录。若七个文件已备齐，可以跳过下载。预检需要至少 5 400 MiB 空闲显存，模型和对照权重同时保留。程序在独立进程里替换调用并恢复，不改动模型文件或安装的库。

```bash
export Q3="$HOME/models/Qwen3-1.7B"
hf download Qwen/Qwen3-1.7B config.json generation_config.json tokenizer.json tokenizer_config.json \
  model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir "$Q3"
python3 quality.py > "$DUMP_LAYOUT/quality.json"
python3 sides.py "$DUMP_LAYOUT/quality.json" > "$DUMP_LAYOUT/sides.json"
```

`quality.py` 用 3900 批选择回退层。直接查表用 3901–3904，两级查表用 4931–4935。前者全部命中后才加入后者。固定随机数的短续写只用于定位分叉。`send` 模拟部分和的数值传输，`kv` 只改变最后一行对历史的读取。`sides.py` 可单独运行，默认读随包题目。它拆分第 39 章的两侧量化和残留区，记录首批 28 层的激活码对比。`matched` 表示三个重复路径的逐题摘要是否与输入记录完全一致。重新运行后，用 `python3 read.py "$DUMP_LAYOUT"` 检查新记录，需先完成全部采集并保留 `ncu/counts.json`。同一版本在不同设备、驱动或执行顺序下也可能选出不同的层或词元。

## 第 40–42 章的换批、硬件需求与算子替换

在 `examples/inference-kernels` 下进入 `capstone`。前两条命令只用 Python 标准库，第三条只改变估算使用的显存速率，不会调整设备。

```bash
cd capstone
python3 forecast.py
python3 read.py
python3 read.py --dram 2
```

`forecast.py` 给出新形状的计划和热态瓶颈预测。`read.py` 使用 `results` 的静态记录。配对行依次为默认和候选的中位微秒数、逐对节省的中位数、候选较快的对数及总对数。流水例子的时间单位为周期，统计里的带宽使用十进制 GB/s，容量使用 MiB。

### 从真实设备重新采集

采集设备为 24 SM 的 RTX 4060 Laptop，PyTorch 2.9.0+cu126，Triton 3.5.0，FlashInfer 0.5.2，Transformers 4.57.3。策略与计划解读针对这一版本的 FA2 和本机 SM 数。换卡须重新推算段宽、任务容量及图模式约束，程序有针对本例的断言。不要把这些断言当成跨设备规格。Python 程序将新记录写进 `../runs/capstone`，可设置 `CAP_OUT` 指定其他目录。采集前停下其他主要 GPU 负载。

```bash
python3 trees.py
python3 sweep.py
python3 skew.py
python3 hardware.py
python3 window.py
python3 holdout.py
python3 balance.py
python3 countercheck.py
```

`holdout.py` 与模型实验只在输出目录重建 Python 计划副本和差异，原生内核仍来自本机安装包。需要能够读取该版本的 Python 源文件。先在已知形状上校准，再看预留批的结果。`balance.py` 是追加的页数分布对照，没有用于制定预测。

这两份程序在计时结束后核对普通 `run`、最后一次图重放和返回 LSE 的入口。`checks` 逐请求保存相对 FP64 的误差和位模式不同的分量数。随包的 `holdout.json` 和 `balance.json` 是首测，`holdout_recheck.json` 和 `balance_recheck.json` 是加上核对后的两份完整复测。自己的新记录直接含 `checks`，无需改名。仅重跑这两项时，可在 `capstone` 下直接打开 `../runs/capstone` 中的同名 JSON。

`countercheck.py` 用最长 169 页的输入交换两张页，再在另一张图里只改一个输出分量。它会确认逐行参照和重放检查能分别发现错误，保存 `countercheck.json`。使用普通模式运行 Python，避免 `-O` 关闭教学程序的断言。

CUDA 搬运示例单独使用 Toolkit 12.4 的实验接口。在装备相关工具链的主机执行 `python3 compile_page.py ../runs/page` 可离线编译 SM89 和 SM90a，保存反汇编和指令节选。只在目标匹配且能链接驱动库时加 `--run 89` 或 `--run 90a`。作者只在 SM89 执行了设备检查。WSL 链接时若找不到 `libcuda.so`，可把 `/usr/lib/wsl/lib` 加入 `LIBRARY_PATH`。

`results/loops.txt` 是固定归约的加载、加法及交换指令和 FA2 特化的矩阵指令。`read.py` 按这次布局在 CPU 上重建 128 个线程的归约，并按段宽与 64 位置步长复算三组计数文件。若要核对本机产物，给 `python3 specialize.py` 依次传入第二遍 `_sum.ptx`（同目录有 `_sum.cubin`）和 FlashInfer 的 BF16、128 维、无滑窗分页前向共享库路径。可以在 `TRITON_CACHE_DIR` 中按八条 `ld.global.v4.b32` 找到第二遍。FlashInfer 0.5.2 的库名以 `batch_prefill_with_kv_cache_dtype_q_bf16` 开头，本例用 `posenc_0`、`use_swa_False`、`use_logits_cap_False`、`f16qk_False`。静态提取器针对本机 SM89 的循环地址，编译器改变后需对照自己的分支目标重新定位。

### 两轮写入、逐层干预与整轮测量

沿用前面 Qwen3-1.7B 的 `Q3` 本地目录与《大模型推理原理》工程。两个压缩包各自的 `examples` 目录需要放在同一层合并，或者直接将 `XFER` 改为后者的 `transfer` 绝对路径。本组不需要 SmolLM2。作者环境中最重的校验预检 5900 MiB 空闲显存，实际峰值取决于安装环境。输入是周期性词元，后继按预定编号送入。

```bash
export XFER="$(realpath ../../inference-systems/transfer)"
python3 rounds.py old
python3 rounds.py new
python3 delivery.py
python3 delivery.py repeat
python3 addresses.py
```

`old` 为第 22 章两条请求逐层换入历史，`new` 核对第 42 章的六条请求。`delivery.py` 每次启动一个新进程，分别保留两个文件，包含准备、图重放、真实交付与独立投影汇合。`addresses.py` 另备 28 份地址不同、内容相同的池。它们都需要本机权重。

### 可选的计数器复查

需要有硬件计数权限的 Nsight Compute。下面三行依次采集普通调用、48 次图内调用和 28 次轮换地址读取。最后一组需要上述两份工程与权重。计数与独立计时分开执行，重复采集请选择新的报告目录。

```bash
python3 hardware.py --counts ../runs/counts40
python3 window.py --counts ../runs/window40
python3 hardware.py --counts ../runs/ring40 --ring
python3 read.py --results ../runs/capstone
cd ..
```

最后的复算需要前面的全部 JSON 记录。`--results` 指向的目录若没有 `loops.txt`，程序会提示并使用随包的 SM89 静态指令节选。要改用自己编译的版本，可将 `specialize.py` 的标准输出重定向到该目录下的 `loops.txt`。没有设备或计数权限时直接运行开头的两条离线命令即可。

## 在 GPU 上重做

本轮环境为 Linux x86-64 / WSL2、Python 3.12、RTX 4060 Laptop、PyTorch 2.9.0+cu126、Triton 3.5.0，CUDA Toolkit 12.4.131。沿用推理编译实验的固定版本以便核对内核分派。CUDA 编译和指令转储需要 nvcc 与 cuobjdump，额外采集需要可用的 CUPTI。仅运行 `blocked.py` 不必编译 CUDA 示例。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install triton==3.5.0
python3 ../environments/check.py --profile kernels-gpu
mkdir -p runs
nvcc -arch=sm_89 device.cu -o runs/device
runs/device
nvcc -std=c++17 -O3 -arch=sm_89 -lineinfo -Xcompiler=-fPIC -shared rows.cu -o runs/rows.so
python3 runner.py
python3 blocked.py --dump
cuobjdump -sass runs/o1_s256_w1_generic/row.cubin
python3 bench.py > runs/local.json
python3 report.py runs/local.json
nvcc -std=c++17 -O3 -arch=sm_89 -lineinfo -Xcompiler=-fPIC -shared rotate.cu -o runs/cycle.so
python3 rotate.py > runs/cycle.json
```

`rotate.py` 固定 4096 行轮换 1、4、8、16、32 份输入。当前版本在计时前分别提交 1 到 A+1 次，保证 A 份输入都在末次输出时核对一次，最后还检查回绕。两份旧样本采集时只预检 1、A、A+1 次，计时方法相同。`results/cycle1.json` 与 `results/cycle2.json` 的 samples 为每种份数下的 16 轮事件时间，单位为每次启动的微秒。可以在同一套编译选项下对两个共享库运行 `cuobjdump -sass` 核对 `row_sum<1>` 的机器代码。`results/device.txt` 对应 `device.cu` 的属性查询。

检查可选版本用 `python3 ../environments/check.py --list` 查看当前工具提供的选项。选择其他设备时改成该 CUDA 工具链支持的目标架构，确认 PyTorch、Triton 和显卡驱动都支持它。不要把 sm_89 的寄存器、布局、占用上限或时间作为通过标准。输入只有一张卡，默认设备，当前流。`bench.py` 起步要求至少 1 GiB 可用显存，样本按正反次序成对取，每组 16 对。计时时单独运行，不要同时做剖析。

```bash
python3 trace.py --capture > runs/synthetic.json
python3 trace.py runs/synthetic.json
```

`--capture` 保持相同形状，使用随机输入和指定的 Flash 后端。结果中 source 为 synthetic。注意力数值不应与模型样本比较。设备不支持这条路径时直接读存档。

## 第 6 章的时间线与独立计时

下列命令分开执行，分别用 PyTorch Profiler 和 Nsight Systems 采集，独立比较 16 次启动的同步墙钟。`runs/` 保留在本地。完整轨迹可能包含本机路径和环境信息，交给他人前先检查。

```bash
python3 submit.py time
python3 submit.py kineto
python3 read_submit.py runs/submit.json
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o runs/submit python3 submit.py trace
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum runs/submit.nsys-rep
python3 survey.py --sqlite runs/submit.sqlite > runs/survey.json
python3 survey.py --input runs/survey.json --longest
python3 read_nsys.py runs/submit.sqlite
```

`python3 survey.py` 读的是随包的 `results/survey.json`。先用 `--longest` 看同步，再试 `--range python`、`--range cpp` 或 `--range outside`。`--id 203` 只看一次配对。JSON 里 markers 是主机区间的 [开始，结束]，api 和 gpu 事件的 start、ns 分别是相对同一零点的开始时间和持续时间，单位都是纳秒。gpu 中 kind=2 是这里的设备到主机拷贝。`--sqlite` 从此程序的单线程记录另导出一份，不按内核名过滤。`--input` 读取自己的导出文件，支持相同的排序和筛选。其他程序可能有并发线程、重叠区间、图启动和一个调用对应多个设备活动，不能直接套用这个配对方法。

`results/submit1.json` 与 `submit2.json` 是无采集器的两轮结果，wall_us 为一组 16 次提交到流同步返回的微秒数。`results/submission.json` 从 PyTorch 轨迹筛选，`results/nsys.json` 从 Nsight Systems 2026.1.3 的 SQLite 导出中筛选。两者的 api、gpu、sync 都存 [相对本组标记起点的纳秒数，持续纳秒数]。id 为当前进程内的关联号。读取器针对示例的单进程、单流和指定版本，若记录格式不同，先检查事件名、单位与 CUDA 设备轨道。早期版本若只有主机调用，可以直接读取存档。

## 第 6–7 章的硬件计数

实测环境是上述设备、WSL 驱动 617.71 和 Nsight Compute 2024.1.1。没有性能计数器权限可直接 `python3 read_counters.py`。复采时使用同一终端设置下列变量，输出名换成尚未使用的路径。指标名和区间能力因版本与设备而异。

```bash
l2=lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum
l2=$l2,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
m=l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
m=$m,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
m=$m,lts__t_sectors_srcunit_tex_op_read.sum,$l2,dram__bytes_read.sum
ncu --kernel-name regex:row_sum --launch-count 1 --replay-mode kernel \
    --cache-control all --clock-control none --metrics "$m" \
    --export runs/aligned python3 one.py 0
ncu -i runs/aligned.ncu-rep --print-units base --csv > runs/aligned.csv
python3 read_counters.py runs/aligned.csv
ncu --kernel-name regex:row_sum --launch-skip 64 --launch-count 1 \
    --replay-mode application --cache-control none --clock-control none \
    --metrics "$l2" --print-units base python3 probe_cycle.py 4
ncu --replay-mode app-range --cache-control none --clock-control none \
    --metrics "$l2" --print-units base python3 probe_cycle.py 4 --range
```

- `results/ncu.json` 是 26 份独立报告的计数摘录。保留了实际的指标名、整数和目标信息。各指标均为 `.sum`，分别以请求、32 字节扇区和字节计。前两条读取脚本的输入是程序轨迹，这里的输入是硬件报告。请勿将不同采集的时间戳或计数器逐次拼在一起。
- `small` 对应 `one.py`。单 warp 行和，8 行满长。offset 按 FP32 元素计。第一轮先 0 后 1，第二轮相反，六项指标共三遍。读数包括行长。`--export` 保存的报告可用上述 `-i` 导出。`read_counters.py` 也能读同样格式的单条目标 CSV，使用英文列名和基本单位。
- `working_set` 对应 `probe_cycle.py`。arrays 可选 1、4、8、16、32，每份 4 MiB。先运行 64 次。single 为第 65 次，flush 为同一位置将 `--cache-control` 改为 `all` 的单份对照，range 为标记内连续 160 次。只采两项 L2 读计数，每份报告实际只需一轮。每组检查最后的行和。不要将单次观测乘以 160 代替整段采集。

## 第 6 章的线程束分工与调度

`python3 read_occupancy.py` 只用标准库。先复算 `timings.json` 与 `repeat.json` 中的 4096 行，再读新增的 `paired1.json`、`paired2.json` 和 `schedulers.json`。w1 和 w4 分别让一个和四个 warp 归约同一行，independent 让一个块的四个 warp 各算一行。资源按每线程寄存器、每块静态共享字节和每 SM 驻留块上限排列。orders 是 18 组计时的执行顺序，每组每个实现各出现一次，event_us 按组记录每次启动的平均微秒。

重跑要先按前文编出 `runs/rows.so`。新内核单独编译。没有采集工具也可以先做三种分工的计时。

```bash
nvcc -std=c++17 -O3 -arch=sm_89 -lineinfo -Xcompiler=-fPIC -shared independent.cu -o runs/independent.so
python3 occupancy.py time > runs/paired.json
python3 read_occupancy.py runs/paired.json
```

若要复采，先选一个实现和一组指标。这里的 48 是这台设备每个 SM 的最大 warp 数，换卡要按自己的设备更改编译目标与上限。`occupancy.py` 的三种采集入口都只标记预热后的 150 次启动。`results/cuda-w4.sass.txt` 为 `runs/rows.so` 中四束版的反汇编。

```bash
work=sm__ctas_launched.sum,sm__warps_active.sum,sm__cycles_active.sum
work=$work,smsp__inst_executed.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_shared_st.sum
slots=smsp__cycles_active.sum,smsp__warps_active.sum,smsp__warps_eligible.sum,smsp__issue_active.sum
stall=smsp__warps_active.sum,smsp__warps_issue_stalled_barrier.sum
cost=smsp__inst_executed.sum,smsp__cycles_active.sum,smsp__issue_active.sum,smsp__cycles_elapsed.sum
ncu --replay-mode app-range --cache-control none --clock-control none \
    --metrics "$slots" --export runs/slots-w4 python3 occupancy.py w4
ncu -i runs/slots-w4.ncu-rep --print-units base --csv > runs/slots-w4.csv
python3 read_occupancy.py runs/slots-w4.csv 48
```

换参数时也换报告路径。`schedulers.json` 每个实现有 3 份 work 和各 2 份 slots、stall、cost，共 27 份单遍报告。各组独立采集。work 计算占用率与共享指令数，slots 看活跃、就绪与发射，stall 检查屏障等待，cost 用同一份报告计算每行指令数和子分区活动周期。各组故意保留原指标全名和整数。第一份 w4/work 的块数与启动几何不符，复算会提示这一次。不要用不同次采集的分子和分母拼一个百分比。

## 可选的注意力对照

`python3 seven.py` 使用随机 BF16 输入比较 7 条与填充至 8 条，设备需支持相应的 Flash SDPA、CUPTI 和 CUDA Graph。这里会核对计算路径、前七条结果以及第八条的写入，分别测量直接调用与图重放。`results/padding.txt`、`results/padding2.txt` 是真实首层的两份记录，末行 JSON 是按采集顺序排列的 32 对原始样本，每对按七条、八条保存，单位为每次调用的微秒。输入不同，数值差异也会不同。

想用相同权重复采时，另取[推理原理的读者工程](https://github.com/jnfkdsn/blog/tree/main/examples/inference-systems)，按其中 [transfer 目录的第 50 章说明](https://github.com/jnfkdsn/blog/tree/main/examples/inference-systems/transfer)准备 `lm-hf581` 环境与本地 SmolLM2-360M 目录。修订 `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`，读取前核对权重文件摘要。需要超过 3 GiB 空闲显存，不会在这里下载权重。下面将两个下载包各自的 `examples` 目录下的课程文件夹放到一起。也可通过 `--transfer` 指向另一工程的 `inference-systems/transfer`。

```bash
python3 ../environments/check.py --profile lm-hf581
python3 seven.py --weights "$SMOL_DIR" --timeline > runs/first.json
python3 trace.py runs/first.json
python3 seven.py --weights "$SMOL_DIR"
```

上面的时间线比较八条和两组四条。最后一条命令会把第八项单独清零，比较七条与八条。图重放使用固定地址。结束前将第八项改为全一，检查这项确实参与了计算且另外七条输出不动。采集器、驱动和设备可能影响关联号、时长及分派，不能把参考时间写成断言。

## 自己实现平方和

新建 `mine.py`，定义 `run(x, lengths, out)`。用自己的 CUDA 或 Triton 内核把每行有效前缀的平方和写进 out。输入为任意一行 0 至 256 个有效元素、列步长 1 的 FP32 视图，lengths 为连续 int32，out 为连续 FP32，均已在同一 CUDA 设备上。保留输入。运行 `python3 practice.py --module mine`。检查器会改变首地址、行距、长度和无效列。读者还要补一组输入并核对自己的分工、资源预测和测量方法。小整数使这些特定样本可以逐项精确比较。
