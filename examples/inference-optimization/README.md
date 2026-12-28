# 推理图编译与运行时执行 · 第 1–24 章

解压后进入 `examples/inference-optimization`。以下命令只使用 Python 3.10+ 标准库，按章复算随包记录。第 21–24 章的设备采集另见[部署实验手册](deploy/README.md)。

## 第 1–3 章的输入、取行与历史

| 内容 | 命令 | 可先检查的地方 |
|---|---|---|
| [两轮进度](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/rows.html) | `python3 read.py` | 查找第一轮 A 交付的编号，核对它下一次出现的位置和写槽 |
| [采样边界](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/sample.html) | `python3 read.py boundary` | 在 B 的第二条 FP32 分界及其相邻值上复核 GPU 选择 |
| [第二轮换序](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/partition/groups.html) | `python3 read.py reorder` | 比较 CA 和 AC 的页槽、取行与返回顺序 |
| [分页读写](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/pages.html) | `python3 read.py counterexample` | 把 A 的第一页指向 C，观察新增写槽和旧历史的检查为何意见不同 |
| [历史与输出](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/observable.html) | `python3 read.py state` | 改取行、改有效槽、只改变无效槽，找出三种后果。继续查看不同实现和切法 |
| [设备轨迹](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/launch.html) | `python3 read.py trace` | 核对 1588 个前向内核，追踪结果复制和主机取回 |
| 一个 API | `python3 read.py trace --id 29847` | 关联号对应主机复制和一项设备活动，事件另用记录代次相连 |

[read.py](read.py) 中的 `rows` 按查询行指针、页指针、物理页号、末页长度解码，和采集的写入下标逐行对照。每请求一段，不填充，页宽为 16。`take` 在整批隐藏状态中取行。这里每段恰好只需末行。`state` 中 `changed_slots` 按请求和逻辑位置比较。`trace` 按提交 API 所在范围归类设备活动。输入记录和检查程序都可直接查看。

### 随包设备数据

- [model.json](results/model.json) 记录固定提示、初始词元、采样随机数、分支选择、实际布局、代表性存储描述符和独立对照。以同一模型的普通前向在检查运行中复制逐轮输入和页池，用它们核对元数据和历史。`ids_view_after_second` 故意延后到第二轮后才读。`live` 错写一处有效历史，`unused` 改无效槽，`take` 保留旧取行，`reverse` 换请求顺序，`remap` 换页分配次序。`verification` 用 Transformers 逐请求整段重算，`isolated` 用同一分块方式逐请求执行并投影所有新增行。
- [split.json](results/split.json) 单独重算 B。`direct` 是 FlashInfer，`gather` 是先收集再调用 PyTorch SDPA，`transformers` 是原生模型。后缀 0 表示整段，14 表示先 14 后 3。`pairs` 各列按位置 14、15、16 排列。`hypothetical` 只用于说明替换随机数后的结果。
- [prefix.json](results/prefix.json) 取 A 的 15 个已有位置。将同样的前缀放进 15 行与 17 行的计算，逐层比较。再保持长度 17 不变，只改最后两个词元。输入沿用随包记录，避免本机采样不同而换了对照对象。
- [activity.json](results/activity.json) 来自另一进程，未在每轮复制页池。原采集的输入、页表、随机数和采样结果都与 `model.json` 对应，`activity.json` 只保留时间线。时间线沿用初次采集。复测时另存了 `model.json` 每轮的 `cuts`（GPU 实际使用的两条 FP32 累计分界）、`controls.reverse_turn`（换序的完整第二轮）和 `controls.boundary_B`（在 B 的分界附近单独重采样）。`ranges` 为 NVTX 范围，`host` 记录 API，`gpu` 记录内核、复制和填充，列名见各自的 `fields`，时间以 `service` 起点为零，单位为 ns。`events` 用 CUDA 事件编号和记录代次对应记录与等待。主机与设备时间戳有微秒级的表观倒置。用依赖关系判断能否读取，避免跨轨道相减求微小间隔。

- [focus.json](results/focus.json) 来自单独的细查采集，只保留 `plan`、`embedding`、`rotary`、`snapshot` 四个范围内的调用和活动。最后一项会额外读取输入与页池，两次采集的事件、时间、关联号分别解释。`read.py trace` 在主报告之后列出细查结果。`--id` 只查主报告。

## 第 4–7 章的捕获图、守卫和状态

以下命令同样只用标准库，只读 [results/capture](results/capture) 中的随包记录。运行 `python3 capture/report.py` 依次查看四章，带 `--fx` 展开各程序。不同实验各自编号，图号不能跨程序比较。

| 命令 | 读数和原始依据 |
|---|---|
| `python3 capture/report.py 4 --fx` | [Qwen3 词表投影](results/capture/qwen.json)的六次调用、图、守卫与字节码。对照 [Inductor 默认设置](results/capture/bridge.json)和[保留精度转换](results/capture/keep.json)的矩阵输入与分数 |
| `python3 capture/report.py 5 --fx` | [断图、继续执行与分支图](results/capture/branch-cpu.json)，另查[反汇编](results/capture/step.txt)。[预热后的八次调用](results/capture/warm.json)与[设备复制和同步](results/capture/transfers.json)按范围对应 |
| `python3 capture/report.py 6 --fx` | [输入形状、分组、筛选与重编译](results/capture/shapes.json)、[历史长度与容量](results/capture/width.json)和[两种导出声明](results/capture/domain.json)，比较 4 行与 8 行的分组，找出 10 行在哪个接口失败 |
| `python3 capture/report.py 7 --fx` | [写入声明、死代码消除、导出图和包装函数](results/capture/effects.json)。[同一批真实输入的首层注意力](results/capture/qwen.json)位于 `data.attention`，`discard` 固定第二轮输入、只改变收到的历史 |

[lines.txt](results/capture/lines.txt) 保留诊断日志和生成代码的相关行。`new` 是本次调用中新交付给观察后端的图号，`run` 是执行顺序。返回 `gm.forward` 的[观察后端](capture/observe.py)只用来分清捕获和执行。只有 `bridge.py` 在这组实验中另行调用 Inductor。第 7 章 [effects.py](capture/effects.py) 的 `wrong` 故意违反注册约定，只用于复现接口错误。

## 第 8–12 章的生成程序和实现选择

[分区与选择](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/partition/boundaries.html)可以离线阅读。[报告程序](partition/report.py)使用 Python 3.10+ 标准库。省略章号顺序运行，追加 `--code` 展开图、包装函数或关键日志。自采结果保存在自己的目录中，不覆盖随书数据。

| 命令 | 对照材料 |
|---|---|
| `python3 partition/report.py 8` | [同一捕获图的两种分区](results/partition/cuts.json)、[两种设备记录范围](results/partition/replay.json)和[十个区间、八种切法的计时](results/partition/chain.json) |
| `python3 partition/report.py 9 --code` | [调度依赖](results/partition/ir.txt)、[内核循环](results/partition/loops.txt)、[线程布局与 PTX](results/partition/layout.txt)及[页池更新](results/partition/update.json)。`parts` 中的 `captured`、`lowered`、`wrappers` 分别是送入编译的 FX、内部编译入口和最终调用体 |
| `python3 partition/report.py 10 --code` | [矩阵投影候选](results/partition/choices.json)、[调优日志前列](results/partition/selection.txt)、[四次换批](results/partition/flash.json)及 [vLLM 分组](results/partition/groups.json)。计数包含各次预热 |
| `python3 partition/report.py 11 --code` | [五进程区间](results/partition/cold.json)、[实际键与尺寸守卫](results/partition/keys.txt)以及一条合成队列的 P99 |
| `python3 partition/report.py 12` | 在[第一进程](results/partition/padding.json)指定长度上拟合，在其余长度和[另一进程](results/partition/repeat.json)上检查。`timings_us` 每对按七条、八条排列，顺序交替采集 |

第 9 章另附一次独立进程的[分区复测](results/partition/recut.json)。第 10 章在 CPU 调用 vLLM 的分组与换序函数，实际模型的换序对照来自 `read.py reorder`。这两项记录可以对照行指针，采集时各自独立。

[plan.py](partition/plan.py) 另含小规模精确算法与穷举对照。运行 `python3 partition/check_plan.py`，从返回路径和分派重算费用并检查一次性迭代器。链上费用取自实际测量，分桶与显存例的价格为合成值。留出检验只用实测配对差，部署费和负载权重是假设。独立实践见[混合长度的常驻程序](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/partition/practice.html)。

## 第 13–16 章的计划更新与重放

按章查看实测记录。省略章号会依次运行四项。加 `--code` 查看主机启动、设备网格和内存块，加 `--dir` 可指定放齐相应 JSON 文件的目录。

| 阅读位置 | 离线命令 | 核对对象 |
|---|---|---|
| [变长注意力](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/workload.html) | `python3 graphs/report.py 13` | 按页数枚举片宽，重建任务、有效位与归并表，比较过期计划与更新后的误差 |
| [流捕获](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/record.html) | `python3 graphs/report.py 14` | 两流依赖、八次读数、捕获错误、未刷新取行表的预测 |
| [编译与重放](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/variants.html) | `python3 graphs/report.py 15 --code` | 分派键、五条路径、重放前后的编译收益及[两行与八行投影](results/graphs/padding.txt) |
| [图内存池](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/pools.html) | `python3 graphs/report.py 16 --code` | 输出形状与底层容量、两种池、六个时点的段与块 |

[独立实践四](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/practice.html)可以只用标准库尝试新计划的边界条件，或另写一个 GPU 程序改动捕获区域。离线命令读的是随包数据，不能用来判断自己的设备快慢。

## 第 17–20 章的并发、验证与状态

```bash
python3 inflight/ordering.py
python3 inflight/report.py 17
python3 inflight/report.py 18
python3 inflight/report.py 19
python3 inflight/report.py 20
```

第一条在 CPU 上枚举依赖允许的次序，模拟取消与旧结果到达。其余命令从 `results/inflight` 复算，也可省略章号一次看完。

- 17 读 `lane.json` 和 `repeat.json`。每项活动给出相对开始时间、持续时间（均为微秒）、流号与传输字节数。`us` 各行是同一轮的设备事件时间与主机时间。程序把所有区间端点排序，按相邻两点间的活跃类型计算交集和空档，另配对每批上传与下载求平均在途时间和在途批数。
- 18 用 `rows.json` 的四张短表重新推算逻辑位置、取行和分页写入，核对当前与后继差异。`top` 顺序为试验、参照。
- 19 从 `tree.json` 的父行恢复祖先、复算接受路径与停止，用 `row2` 和 `row3` 的候选分数复算两种抽样分歧，再按末次访问的节点分组，计算本轮输出序列的总变差。全词表 TV 和分数差是设备采集的摘要，包内不含完整 logits。
- 20 从 `mixed.json` 复算检查点容量和空间坐标，对照不恢复全部窗口的单步回退、同实例交错预填充及零嵌入追加后的历史，再对 `router.json` 的有效排列逐块核对。恢复与视觉试验用普通前向，专家排列与小矩阵乘法一起在图上重放。

## 第 21–24 章的部署、两轮追踪与联合实验

从头读到第 21 章，或已熟悉模型调用、分段与重放的读者，可以直接运行 `python3 deploy/report.py 21`。换成 22、23、24 或 service，复算跨设备、vLLM 双轮、四组对照和请求时间。第 1 章由 A 生成的逗号在这里作为提示末项。先核对两轮取行和页表，再读设备记录。详见[采集与证据说明](deploy/README.md)。

## 可选的设备采集

本机为 RTX 4060 Laptop GPU，WSL2，驱动 617.71。用 [pages-gpu 环境](../environments/README.md)，PyTorch 2.9.0+cu126、Transformers 4.57.3、FlashInfer 0.5.2 FA2、Nsight Systems 2026.1.3，准备匹配的 CUDA 编译工具和 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) 原始权重和分词器。运行 `python ../environments/check.py --profile pages-gpu` 核对环境。`device.py` 启动时检查至少有 5 GiB 空闲显存，实际占用随平台变化。首次编译库内核可能需要额外缓存空间。只读取本地模型文件。

另取[推理原理实验包](https://jnfkdsn.github.io/blog/examples/labs/inference.zip)。解压后把 `XFER` 指向其中 `examples/inference-systems/transfer`，保留其同级目录 `engine`。实际使用 `engine/pages.py` 的页池、`engine/device_pages.py` 的分页读写和 `engine/qwen3.py` 的前向。`Q3` 指向含 `config.json` 的模型目录。以下命令从本课实验目录执行，两处示意路径换为本地位置。

```bash
export Q3=/path/to/Qwen3-1.7B
export XFER=/path/to/inference/examples/inference-systems/transfer
export TRACE_OUT="$PWD/runs/first"
mkdir -p "$TRACE_OUT"
python first/device.py
python first/split.py
python first/prefix.py
python read.py --dir "$TRACE_OUT"
python read.py state --dir "$TRACE_OUT"
python read.py boundary --dir "$TRACE_OUT"
python read.py reorder --dir "$TRACE_OUT"
```

[device.py](first/device.py) 的 `Session.turn` 在前向前完成页表、计划和取行准备。A 的前 15 个词元和 B 的前 14 个词元提前处理，A 还用贪心选出第一个逗号。正式两轮为 Top-3 随机选择。采集时用 [split.py](first/split.py) 独立复验切分，用 [prefix.py](first/prefix.py) 单独检查前缀。只在跟踪运行中记录 NVTX 指定范围的时间线。

```bash
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite --output="$TRACE_OUT/trace" python first/device.py --profile
python first/extract.py "$TRACE_OUT/trace.sqlite" "$TRACE_OUT/activity.json"
python read.py trace --dir "$TRACE_OUT"
python -c 'import os,json,pathlib; p=pathlib.Path(os.environ["TRACE_OUT"]); assert json.loads((p/"profile.json").read_text())==json.loads((p/"model.json").read_text())["schedule"]'
```

要区分计划准备和输入快照，再单独采一次。保持上面设置的环境，主报告仍保存在原目录。

```bash
mkdir -p "$TRACE_OUT/detail"
TRACE_OUT="$TRACE_OUT/detail" nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite --output="$TRACE_OUT/detail/inspect" python first/device.py --inspect
python first/extract.py "$TRACE_OUT/detail/inspect.sqlite" "$TRACE_OUT/focus.json" --focus
python -c 'import os,json,pathlib; p=pathlib.Path(os.environ["TRACE_OUT"]); assert json.loads((p/"detail/profile.json").read_text())==json.loads((p/"profile.json").read_text())'
python read.py trace --dir "$TRACE_OUT"
```

程序以新建方式保存结果。再次采集请换一个空目录。若配置不同，采样、浮点误差、短名、流编号和关联号都可能变化。先核对两个运行的行表和输出是否一致，再决定能否连读。`extract.py` 依赖本版单设备、单进程导出表，要求服务区间内的主机调用能唯一对应活动。没有有效的设备记录时，检查工具版本和设备访问权限。

**时间线用于恢复依赖。** 这些短提示、一个已预置的前缀和同步交付不能代表高并发服务，不能用这份采集比较吞吐。独立实践见[审查提前执行](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/practice.html)。

## 可选的第 4–7 章重新采集

从 `examples/inference-optimization` 运行。原记录使用上面的 `pages-gpu` 环境和 Python 3.12.4。CPU 组只需其中的 PyTorch 和标准库，无需权重和 GPU。请用新目录，结果文件不覆盖。报告工具始终读随包数据，自己跑出的记录到 `RUN_DIR` 中查看。

```bash
export RUN_DIR="$(mktemp -d)"
echo "$RUN_DIR"
TORCH_LOGS=guards,graph_breaks,recompiles python capture/branch.py 2>"$RUN_DIR/branch.log"
TORCH_LOGS=dynamic,recompiles python capture/symbolic.py 2>"$RUN_DIR/symbolic.log"
python capture/width.py
python capture/domain.py
python capture/effects.py
```

`domain.py` 包含预期的导出失败。`symbolic.py` 有意达到重编译限制。优先核对程序路径、断图原因和具体输入，私有诊断接口、字节码偏移、守卫文本、源码临时变量名都可能随版本改变。

测同步只需 CUDA、PyTorch 与 Nsight Systems，不用模型。采集在预热后开始，命令接续上面的 `RUN_DIR`。

```bash
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite --output="$RUN_DIR/sync" python capture/sync.py
python capture/unpack.py "$RUN_DIR"
```

重做真实输入对照还需要上面的 `XFER`、`Q3`、CUDA 工具链和依赖。程序各自采集模型输入，彼此独立，不用先跑 `first/device.py`。两次 Inductor 试验分别在新进程和新缓存目录中执行，首次编译需要等待。

```bash
TORCH_LOGS=guards,recompiles python capture/qwen.py 2>"$RUN_DIR/qwen.log"
TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/default" TORCH_LOGS=output_code \
  python capture/bridge.py 2>"$RUN_DIR/bridge.log"
TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/keep" TORCH_LOGS=output_code \
  python capture/bridge.py --keep-casts 2>"$RUN_DIR/keep.log"
```

先查 `qwen.json` 的 `same_schedule`，请求或采样不同就先比较实际行表。`bridge.py` 使用 PyTorch 2.9 的内部诊断接口观察外部矩阵乘法，只适用于保留这种调用的生成代码。若调用消失或后端改用其他模板，先读自己的 `output_code` 再选观察点。日志和设备事件含有额外工作，不能用这几次运行估计服务延迟。

## 可选的第 8–12 章重新采集

进入 `examples/inference-optimization`，在有 CUDA 和编译工具的 Linux 环境运行。原记录使用 PyTorch 2.9.0+cu126、Triton 3.5.0、Python 3.12 与上面同一台设备。需要 profiler 能采到 CUDA 活动。内部编译入口、生成代码格式和私有配置随版本变化。默认只读报告无需这些依赖。

```bash
export RUN_DIR="$(mktemp -d)"
echo "$RUN_DIR"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/inductor"
export TRITON_CACHE_DIR="$RUN_DIR/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1

TORCH_LOGS=ir_pre_fusion,ir_post_fusion python partition/cuts.py 2>"$RUN_DIR/ir.log"
python partition/replay.py
TORCH_LOGS=recompiles python partition/chain.py 2>"$RUN_DIR/chain.log"
TORCH_LOGS=autotuning python partition/choices.py 2>"$RUN_DIR/choices.log"
TORCH_LOGS=guards,recompiles python partition/flash.py 2>"$RUN_DIR/flash.log"
python partition/cold.py
```

这些命令无需模型。另在装有 vLLM 0.11.2 的 `pages-gpu` 环境中运行 `python partition/groups.py` 可复采元数据分组，只调用 CPU 上的辅助函数。单次运行在不同文件中保存 JSON、轨迹和生成程序。每次重采请使用新目录和新进程。`cuts.py` 与 `replay.py` 保持分区相同，只有后者另录设备图。`chain.py` 让十种区间在同一代码对象下共存，进程内临时调高重编译限制。`choices.py` 后两组临时改变候选筛选，保留原硬件约束，属于诊断对照。只在干净的独立进程运行，不要在已有服务中改变私有接口。`cold.py` 从全新子目录开始依次启动五个进程。首次编译可能较慢，避免与其他负载同时计时。

重新取得 Qwen3 首层输入时按第 1–3 章配置 `Q3`、`XFER`、`TRACE_OUT`，使用相同的 `pages-gpu` 和本地权重。脚本先运行原模型，再编译第 7 章的教学读写算子。

```bash
python partition/update.py
```

第 12 章的两个进程另用 Transformers 5.5.3，PyTorch 与 Triton 同上。只需本地 [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) 的模型文件，程序核对权重校验和。两个进程都写各自的 `padding.json`，随书数据将第二份改名为 `repeat.json`。脚本使用有规律的词元编号，计时从准备好投影之后开始。

```bash
export SMOL=/path/to/SmolLM2-360M
FIRST_ROW=0 RUN_DIR="$RUN_DIR/first" python partition/padding.py
FIRST_ROW=100 RUN_DIR="$RUN_DIR/second" python partition/padding.py
```

每个长度分别记录七条和八条的只读设备轨迹，另采普通调用、图重放、末项 K/V 更新后调用的配对时间。每项 32 对，每次 100 轮。先核对前七条、独立占位行和后继读取，再比较时间。轨迹、缓存、模型权重和机器特定的生成模块只保存在本地。

## 可选的第 13–16 章重新采集

[重放专题](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/graphs/workload.html)沿用上述 `pages-gpu` 环境。随包记录来自 24 个 SM 的 RTX 4060 Laptop GPU，PyTorch 2.9.0+cu126、FlashInfer 0.5.2 的 FA2 后端、原生缓存分配器，CUDA C++ 程序单独用 CUDA Toolkit 12.4 编译。使用支持 CUDA 活动采集的 profiler。下面从本课实验根目录开始，使用独立的空目录。切换显卡时需要重新确认任务容量、阈值和编译目标。

```bash
export RUN_DIR="$(mktemp -d)"
echo "$RUN_DIR"
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/inductor"
export TRITON_CACHE_DIR="$RUN_DIR/triton"

# 无需模型
python graphs/schedule.py
nvcc -std=c++17 -arch=sm_89 graphs/binding.cu -o "$RUN_DIR/binding"
"$RUN_DIR/binding" > "$RUN_DIR/binding.json"
python graphs/unsafe.py
python graphs/pools.py
python3 graphs/report.py 13 --dir "$RUN_DIR"
```

`schedule.py` 解读固定版本的私有工作区格式，含一次故意保留旧计划的执行，以及一次建表失败后不再重放的试验。离线推导固定两个请求、每请求一个查询块和页宽 16，从记录读出 SM 数并推算分片上限。原卡每头六个位置，强制每片 16 页会需要 18 个位置。在 72 个或更多 SM 的设备上，18 个位置可能放得下，脚本会从 16 页向下找真正超出容量的片宽。复采限 FlashInfer 0.5.2，换设备还要核验所选后端、误差与工作区布局。`unsafe.py` 在独立进程内触发并检查预期的错误，不要把它放进服务进程。`pools.py` 只观察自己创建的池，快照中的段大小不保证跨环境相同。

下面的分派试验直接调用 vLLM 0.11.2 的 Python 类，构造最小配置，无需加载模型或启动服务。两次 `modes.py` 运行则需要按第 1–3 章设置 `Q3` 和 `XFER`，使用相同的本地 Qwen3-1.7B 权重和推理原理实验。每次在新进程里采集，第二次只把结果 JSON 作为 `repeat.json` 放进同一份报告。模型加载、预热和轨迹采集均在计时外。

```bash
python graphs/dispatch.py
python graphs/modes.py
RUN_DIR="$RUN_DIR/repeat" python graphs/modes.py
cp "$RUN_DIR/repeat/modes.json" "$RUN_DIR/repeat.json"
python3 graphs/report.py --dir "$RUN_DIR"
```

第 15–16 章另有一组可选的行填充对照。让第一份存储检查沿用上述编译缓存，第二份从空目录开始。然后另开两个进程，分别在每个进程内同时比较两行和八行。

```bash
python graphs/modes.py --storage-only
RUN_DIR="$RUN_DIR/new" TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/new/inductor" \
  TRITON_CACHE_DIR="$RUN_DIR/new/triton" python graphs/modes.py --storage-only
cp "$RUN_DIR/new/storage.json" "$RUN_DIR/fresh.json"
python graphs/padding_control.py
RUN_DIR="$RUN_DIR/control2" python graphs/padding_control.py
cp "$RUN_DIR/control2/control.json" "$RUN_DIR/control2.json"
python3 graphs/report.py 15 --dir "$RUN_DIR"
python3 graphs/report.py 16 --dir "$RUN_DIR"
```

两次自动选择可能相同。随包 `results/graphs/padding.txt` 保留了生成的调用代码片段和原始轨迹中的完整投影内核名。复采时可以在命令前加 `TORCH_LOGS=output_code` 查看代码。比较 `storage.json` 和 `fresh.json` 的 `output.storage` 前，先核对生成代码中 `extern_kernels.mm` 写入几行、如何返回视图。强制对照依赖这个版本的 Inductor 内部选项，脚本核对两种产物的实际容量。若目标未获得这两种形状，就不能照搬行数对照。`control.json` 里的 `tail` 含末段的输入复制，`projection` 只复制两行已归一化的输入并重放投影。两组各自按轮相减，不跨窗口配对。若自采报告出现 `WARNING: valid outputs differ`，先检查有效行的数值变化，再判断能否直接比较时间。

`modes.json` 和 `repeat.json` 中的每对时间依次为 CUDA 事件间隔和主机等待完成的墙钟时间，均按组除以调用次数，单位为微秒。采集脚本保留原始轨迹在本地，随包 JSON 只列与比较有关的活动。跨设备、软件版本或输入重新测量时应重新检查数值与路径，不能把两次物理采集当作固定答案。

## 可选的第 17–20 章设备实验

以下各命令都从本工程根目录启动独立进程，使用新的输出目录。已有的 JSON 不会被覆盖。若重采，请改用新目录名。第 17–19 章沿用上文的 `Q3`、`XFER` 和 GPU 环境（Python 3.12、PyTorch 2.9.0+cu126、Transformers 4.57.3、FlashInfer 0.5.2）。第 17 章还需 CUPTI 设备跟踪可用，跟踪缺失时不能据此认定零重叠。

```bash
export RUN_DIR="$PWD/runs/inflight"
mkdir -p "$RUN_DIR"
python inflight/lane.py
RUN_DIR="$RUN_DIR/second" python inflight/lane.py
python inflight/tail_rows.py
python inflight/branches.py
python3 inflight/report.py 17 --dir "$RUN_DIR"
python3 inflight/report.py 18 --dir "$RUN_DIR"
python3 inflight/report.py 19 --dir "$RUN_DIR"
```

`lane.py` 读取首层投影权重，其余两项需要完整 Qwen3。第二轮时间线仍名为 `lane.json`，在随包记录中改名为 `repeat.json`。树程序用固定权重、采样输入与路径作回归断言，换设备或内核有可能改变 top-k 和分界，先查标准输出的分数表与路径。0.05 是对这里固定样本的宽松复查值，不代表一般允许误差。

第 20 章两个程序分别运行。都保留上面的 `XFER` 与已建立的 `RUN_DIR`，沿用[推理原理迁移实验](https://github.com/jnfkdsn/blog/blob/main/examples/inference-systems/transfer/README.md)的固定材料。只使用本地模型，不自动下载。

- 路由程序沿用 vLLM 0.11.2、Triton 3.5.0 和 PyTorch 2.9.0+cu126。将 `M35` 指向上述迁移实验中 LFM2-8B-A1B 的 `moe` 目录，只需其分片中抽出的 `gate.weight` 和 `expert_bias`，由迁移程序核对字节摘要。运行 `python inflight/route.py`。只采集对齐与分派后的一次小投影。
- 图文与递推实验另用 Transformers 5.8.1、tokenizers 0.22.2、Pillow、PyTorch 2.9.0+cu126。将 `Q08` 指向迁移实验的 Qwen3.5-0.8B 目录（版本 `2fc06364715b967f1860aea9cf38778875588b17`）。运行 `python inflight/mixed.py`。本次使用 PyTorch 的门控递推实现，不安装 FLA 和 causal-conv1d 快速路径。图像现场构造，无外部图片依赖。程序故意将八行零嵌入当作有效续文，再裁回 40 行，分别记录当前输出、历史差异和同一后继。两项采集都完成后，运行 `python3 inflight/report.py 20 --dir "$RUN_DIR"`。

`--dir` 只从指定位置取数。第 17 章优先读 `repeat.json`，没有时读 `second/lane.json`。第 19 章每次恢复编号与掩码，先保存基准，在全部干预结束后再以原输入重放，确认各层 KV 已恢复，才进行路径收拢。

离线报告可以从设备活动重算在途时间，从页表重建逻辑位置，从候选表和随机数重走两条抽样路径，从路由记录检查分块与每个任务的归属。输出中全词表的概率距离和各层状态的差异数来自设备采集，报告只核对它们与实验约定是否一致。随包没有完整权重、历史张量与全词表分数。要重算这些指标，需要运行相应的设备程序。检查依赖 Python 断言，请保持默认模式。
