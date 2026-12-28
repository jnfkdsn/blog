# 推理图编译与运行时执行 · 第 1–7 章

解压后进入 `examples/inference-optimization`。以下命令只使用 Python 3.10+ 标准库，读取同一份两轮运行记录及配套对照。

| 内容 | 命令 | 可先检查的地方 |
|---|---|---|
| [两轮进度](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/rows.html) | `python3 read.py` | 查找第一轮 A 交付的编号，核对它下一次出现的位置和写槽 |
| [分页读写](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/pages.html) | `python3 read.py counterexample` | 把 A 的第一页指向 C，观察新增写槽和旧历史的检查为何意见不同 |
| [历史与输出](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/observable.html) | `python3 read.py state` | 改取行、改有效槽、只改变无效槽，找出三种后果。继续查看不同实现和切法 |
| [设备轨迹](https://jnfkdsn.github.io/blog/book/courses/inference-optimization/entry/launch.html) | `python3 read.py trace` | 核对 1588 个前向内核，追踪结果复制和主机取回 |
| 一个 API | `python3 read.py trace --id 29847` | 关联号对应主机复制和一项设备活动，事件另用记录代次相连 |

[read.py](read.py) 中的 `rows` 按查询行指针、页指针、物理页号、末页长度解码，和采集的写入下标逐行对照。每请求一段，不填充，页宽为 16。`take` 在整批隐藏状态中取行。这里每段恰好只需末行。`state` 中 `changed_slots` 按请求和逻辑位置比较。`trace` 按提交 API 所在范围归类设备活动。输入记录和检查程序都可直接查看。

## 第 4–7 章的捕获图、守卫和状态

以下命令同样只用标准库，只读 [results/capture](results/capture) 中的随包记录。运行 `python3 capture/report.py` 依次查看四章，带 `--fx` 展开各程序。不同实验各自编号，图号不能跨程序比较。

| 命令 | 读数和原始依据 |
|---|---|
| `python3 capture/report.py 4 --fx` | [Qwen3 词表投影](results/capture/qwen.json)的六次调用、图、守卫与字节码。对照 [Inductor 默认设置](results/capture/bridge.json)和[保留精度转换](results/capture/keep.json)的矩阵输入与分数 |
| `python3 capture/report.py 5 --fx` | [断图、继续执行与分支图](results/capture/branch-cpu.json)，另查[反汇编](results/capture/step.txt)。[预热后的八次调用](results/capture/warm.json)与[设备复制和同步](results/capture/transfers.json)按范围对应 |
| `python3 capture/report.py 6 --fx` | [输入形状、分组、筛选与重编译](results/capture/shapes.json)、[历史长度与容量](results/capture/width.json)和[两种导出声明](results/capture/domain.json)，比较 4 行与 8 行的分组，找出 10 行在哪个接口失败 |
| `python3 capture/report.py 7 --fx` | [写入声明、死代码消除、导出图和包装函数](results/capture/effects.json)。[同一批真实输入的首层注意力](results/capture/qwen.json)位于 `data.attention`，`discard` 固定第二轮输入、只改变收到的历史 |

[lines.txt](results/capture/lines.txt) 保留诊断日志和生成代码的相关行。`new` 是本次调用中新交付给观察后端的图号，`run` 是执行顺序。返回 `gm.forward` 的[观察后端](capture/observe.py)只用来分清捕获和执行。只有 `bridge.py` 在这组实验中另行调用 Inductor。第 7 章 [effects.py](capture/effects.py) 的 `wrong` 故意违反注册约定，只用于复现接口错误。

## 第 1–3 章的随包设备数据

- [model.json](results/model.json) 记录固定提示、初始词元、采样随机数、分支选择、实际布局、代表性存储描述符和独立对照。以同一模型的普通前向在检查运行中复制逐轮输入和页池，用它们核对元数据和历史。`ids_view_after_second` 故意延后到第二轮后才读。`live` 错写一处有效历史，`unused` 改无效槽，`take` 保留旧取行，`reverse` 换请求顺序，`remap` 换页分配次序。`verification` 用 Transformers 逐请求整段重算，`isolated` 用同一分块方式逐请求执行并投影所有新增行。
- [split.json](results/split.json) 单独重算 B。`direct` 是 FlashInfer，`gather` 是先收集再调用 PyTorch SDPA，`transformers` 是原生模型。后缀 0 表示整段，14 表示先 14 后 3。`pairs` 各列按位置 14、15、16 排列。`hypothetical` 只用于说明替换随机数后的结果。
- [prefix.json](results/prefix.json) 取 A 的 15 个已有位置。将同样的前缀放进 15 行与 17 行的计算，逐层比较。再保持长度 17 不变，只改最后两个词元。输入沿用随包记录，避免本机采样不同而换了对照对象。
- [activity.json](results/activity.json) 来自另一进程，未在每轮复制页池。两次 `schedule` 对照一致。`ranges` 为 NVTX 范围，`host` 记录 API，`gpu` 记录内核、复制和填充，列名见各自的 `fields`，时间以 `service` 起点为零，单位为 ns。`events` 用 CUDA 事件编号和记录代次对应记录与等待。主机与设备时间戳有微秒级的表观倒置。用依赖关系判断能否读取，避免跨轨道相减求微小间隔。

- [focus.json](results/focus.json) 来自单独的细查采集，只保留 `plan`、`embedding`、`rotary`、`snapshot` 四个范围内的调用和活动。最后一项会额外读取输入与页池，两次采集的事件、时间、关联号分别解释。`read.py trace` 在主报告之后列出细查结果。`--id` 只查主报告。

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
TORCH_LOGS=graph_breaks,recompiles python capture/branch.py 2>"$RUN_DIR/branch.log"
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
