# 部署选择与跨层验证

从实验包的 `examples/inference-optimization` 运行下列命令。Python 3.10 以上标准库即可。保留默认断言，报告只读 `results/deploy`。

```bash
python3 deploy/report.py 21
python3 deploy/report.py 22
python3 deploy/report.py 23
python3 deploy/report.py 24
python3 deploy/report.py service
```

`aot`、`trt` 记录同一个 1024 列投影。`crossing` 记录显式 CPU/GPU 切分与两条强制后继。`engine`、`again` 是两次完整模型的编译进程，`base` 是未编译路径。`coarse` 与 `fine` 是独立准备不同规格的启动记录。`matrix` 和 `matrix2` 分别重放固定请求与两组到达，`state` 在计时外取回每层历史。`holdout` 留给独立实践。

`trace.json` 给出每步的分区计数、图启动对应的设备内核数、部分网格与事件。`sample` 只是便于定位的摘录，不能按它的长度统计整轮工作。`timeline_us` 只在单流有间隙时汇总内核、复制和清零区间的并集及空隙。`idle` 表示该条流没有上述活动覆盖的时间。`submitted_after` 是最大空隙后第一项的主机发起时刻减去前一段设备活动结束时刻，可能为负。

报告从请求、页表、轨迹摘要和时刻重新计算映射、字节数、配对差、交互与延迟。全量张量、模型、编译库、引擎文件和原始跟踪只在采集端保存。要重算最大绝对差、全词表分布距离、各位置 KV 不同项，需要重做采集。以下顺序按数据依赖安排，可以直接阅读上面的记录。

## 设备采集条件

与[课程工程](../README.md)共用 Qwen3-1.7B，固定版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。将 `Q3` 设为含两份 safetensors 分片、分片索引、模型配置、tokenizer.json 和 tokenizer_config.json 等分词器文件的完整本地目录。直接传编号也会在初始化阶段装载分词器。记录中的 revision 是约定版本，程序不会联网下载或核验仓库提交。测试环境为 WSL、RTX 4060 Laptop GPU 8 GiB、Python 3.12、PyTorch 2.9.0+cu126、vLLM 0.11.2、Triton 3.5.0。使用与该环境相容的 CUDA 工具链、C++ 编译器及 safetensors。TensorRT 只在独立的两个命令中需要，实测 CUDA 12 版 10.13.3.9。使用不同的 PyTorch 或 vLLM 时先检查内部函数、采集字段、缓存文件格式及变长后端。

请只装载自己构建或来源可信的二进制。这里的 Python 入口会加载本地模型、调用编译器或生成设备代码。保持 GPU 空闲，串行执行。vLLM 入口仅用于隔离的教学进程，会临时替换类方法，不能接入在线服务。普通运行和改变分派的对照都经同一同步引擎，单卡、无异步调度、不加载远程模型代码。单次启动可能需要几十秒，编译缓存、模型与轨迹需要额外磁盘空间。

```bash
export CUDA_VISIBLE_DEVICES=0
export Q3=/path/to/Qwen3-1.7B
export ROOT="$(mktemp -d)"
export VLLM_CACHE_ROOT="$ROOT/vcache"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/inductor"
export TRITON_CACHE_DIR="$ROOT/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
```

每次采集用新的根目录。`runner.py` 的记录使用独占创建，避免将新测量混入旧记录。若机器显存不足或没有 CUDA Profiler 活动，不应把删掉的对照按零值填入报告。

## 取得两轮真实隐藏状态和引擎轨迹

```bash
export RUN_DIR="$ROOT/engine"
python deploy/trace_engine.py
python3 deploy/extract.py "$RUN_DIR"
export STEPS="$RUN_DIR"
export RUN_DIR="$ROOT/again"
python deploy/trace_engine.py
python3 deploy/extract.py "$RUN_DIR"
export RUN_DIR="$ROOT/base"
python deploy/trace_engine.py --eager
python3 deploy/extract.py "$RUN_DIR"
RUN_DIR="$STEPS" python deploy/compare_steps.py "$STEPS" "$ROOT/base"
```

在 `$VLLM_CACHE_ROOT/torch_compile_cache` 中找这次运行的 `rank_0_0/backbone/computation_graph.py`。用其所在目录作为参数。若缓存中有多个模型或不同设置，按本次日志选择。比较时仅保留逻辑请求与有效位置，不比较空槽。

```bash
find "$VLLM_CACHE_ROOT" -name computation_graph.py
# 替换成上一步查到的 backbone 目录
python3 deploy/structure.py /path/to/rank_0_0/backbone > "$STEPS/structure.json"
python3 deploy/report.py 23 --dir "$ROOT"
```

`trace_engine.py` 分开采集带标记的时间线、带张量读取的状态检查和无跟踪计时。在本环境的 vLLM V1 使用 FlashAttention，默认页长固定为 16，采集第一层的页表并据此读同构的 28 层。更换混合层模型不能直接沿用。重放与逐个提交需要在相同批次上逐项一致，否则先保留差异排查。同未编译路径比较时还要求两轮的输入和位置相同。不同机器不保证第一轮选出相同编号。

## 生成投影包，测量回退

`head.py` 从 `STEPS` 读两次取分行。后续只需要四行隐藏状态和抽出的权重。构建与装载各运行一次独立进程。TensorRT 直接构建网络，不读取 AOTInductor 二进制。若使用独立环境，请让该环境能读同一个 `inputs.pt`。

```bash
export RUN_DIR="$ROOT/aot"
python deploy/head.py
python deploy/package.py build
python deploy/package.py load
python3 deploy/wrapper.py "$RUN_DIR/head.pt2" > "$RUN_DIR/wrapper.json"
export RUN_DIR="$ROOT/trt"
mkdir -p "$RUN_DIR"
cp "$ROOT/aot/inputs.pt" "$RUN_DIR/"
python deploy/engine_plan.py build
python deploy/engine_plan.py run
python3 deploy/report.py 21 --dir "$ROOT"
```

末两组故意对 13 行和 1 行设置越界形状。TensorRT 可以报告 `setInputShape` 错误。只要没有提交无效形状，且正常行数的分数通过核对，就能保留拒绝记录。不能忽略有效输入的建造或执行错误。

```bash
export RUN_DIR="$ROOT/crossing"
mkdir -p "$RUN_DIR"
cp "$ROOT/aot/inputs.pt" "$RUN_DIR/"
python deploy/crossing.py
python3 deploy/copies.py "$RUN_DIR" > "$RUN_DIR/copies.json"
python deploy/follow.py
python3 deploy/report.py 22 --dir "$ROOT"
```

`follow.py` 读取人为压力样本的两个获胜列，转换回词元编号，分别让 A 选择它们。比较第二轮采样前的真实分数。允许列表贯穿两轮，读取最终响应会看到第二次也被强制的结果。

## 分开测量准备、联合策略与服务反馈

```bash
for grid in coarse fine; do
    RUN_DIR="$ROOT/$grid" VLLM_CACHE_ROOT="$ROOT/$grid/vcache" \
    TORCHINDUCTOR_CACHE_DIR="$ROOT/$grid/inductor" TRITON_CACHE_DIR="$ROOT/$grid/triton" \
    python deploy/residency.py "$grid"
done
RUN_DIR="$ROOT/matrix" python deploy/factorial.py
RUN_DIR="$ROOT/matrix2" python deploy/factorial.py --rotate 2
python3 deploy/extract.py "$ROOT/matrix"
python3 deploy/extract.py "$ROOT/matrix2"
RUN_DIR="$ROOT/state" python deploy/state_check.py
python3 deploy/report.py 24 --dir "$ROOT"
python3 deploy/report.py service --dir "$ROOT"
```

在 `fixed.json` 的 `plan` 中依次读请求分配、主干行数、注意力有效行数和图模式。`seed` 含登记，`ms` 只计新请求的首次计算与同步，单位均为毫秒。`service.json` 的 `work` 依次给出到达毫秒、提示长度、构造后缀用的客户编号、输出上限。请求 ID 取到达表的零起始下标。`steps` 先记开始和返回时刻，再跟上述四项。`enter` 是登记开始，`emitted` 是各次返回。到达回放不含前缀准备费。固定输出模式用允许列表，普通贪心模式不设允许列表。两组都固定长度，忽略 EOS。

`state.json` 的 `difference` 相对同组的 00，`vs_warm` 相对 11。`top` 记录采样前最高三列，遇到并列应另查返回的编号。`client8` 对应密集组第 8 号请求，后缀构造参数为 9。其首项可能分歧，第二轮按各自选出的编号继续。不同设备库的归约和选词可能改变文中的结果。若固定对照组的首项也分开，先对齐下一轮输入后再比较状态。

独立实践的两份输入已随包给出。若希望自己采集，运行 `RUN_DIR="$ROOT/holdout" python deploy/holdout.py`，再运行 `python3 deploy/extract.py "$ROOT/holdout"`。
