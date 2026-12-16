# Triton 编译器观察素材

## 从观察目标找入口

- 只有标准库时，用 [GEMM 对读](./gemm_pipeline/README.md)沿保存的两份程序找流水第一次出现的位置。`results/` 是采集时的产物，包含原始文件名和源码行号。核对旧版位置可以查阅[迁移前的版本](https://github.com/jnfkdsn/blog/tree/4a864db9abac7d32d68f05ab42d5153bc0d99e9f/examples/triton)。
- 想改变分块，先读 [GEMM 内核与配置](./gemm_pipeline/kernel.py)。[Attention](./attention_pipeline/observe.py) 与[代价模型](./cost_model/observe.py)共用这份定义。离线编译可看 IR 和指令，实际运行和计时另需设备。
- 想改变编译过程，直接查看 [Pass 执行和快照](./labtools/pipeline.py)、[访存编译](./labtools/memory.py)或[资源查询](./labtools/resources.py)。资源查询会访问已加载的内核。工具链和运行时专题共用 [affine](./target_toolchain/kernel.py)。保留这些目录之间的相对位置。
- [不规则计算](./irregular/README.md)包含稀疏访问与专家路由。模型计算共用 [MiniDecoder 与 SwiGLU](../shared/models/mini_decoder.py)，[采集工具](./irregular/artifacts.py)保存编译阶段与设备指令。

重跑时把新结果写入 `runs/`，用各脚本的 `--help` 确认参数。`--out` 的默认写入位置已经与参考结果分开。读取原记录的工具仍默认从 `results/` 取输入。


这些脚本为算子编译器课程提供可重复的 IR 观察。先从[内容地图](../../docs/notes/compile/triton/index.md)选择问题，再使用相关输入。版本固定为 Triton 3.8.0，源码 commit 为 `c01b6774b1865984607d89d89d3a10833de92037`。[版本核对](./baseline.json)

公开样例中的 `/workspace` 表示采集时的工作区根目录，`/opt/anaconda3` 表示当时的 Python 安装目录。调试位置和工具记录保留相对路径与行号。复现时使用本机路径，记录中的哈希对应采集时的原始文件。

| 文件 | 输入与作用 | 要观察的结果 |
|---|---|---|
| compile_kernels.py | 两种步长的复制、两种 warp 分工的归约、两种流水深度的矩阵乘 | TTIR/TTGIR/LLVM IR/PTX/cubin 与共享内存元数据 |
| layout_stages.py | 复制 kernel 的 TTIR | 初始布局、Coalesce、RemoveLayoutConversions 的变化 |
| one_pass.py / fold_offset.mlir | 含加零的最小 TTIR | canonicalizer 消去 `arith.addi` |
| results/ir_excerpt.txt | 既有六组 sm_89 离线编译摘录 | 布局、临时存储与访存指令 |
| results/row_sum_timing.json | 既有 RTX 4060 Laptop 上的归约计时 | 六轮交替测量与输入配置 |
| results/compiler_tasks/ | 《算子编译器的任务与编译过程》的两种行求和配置 | 实际布局、0/16 字节 shared 需求和 PTX 通信；本次为离线编译 |

从 blog 根目录运行，详细版本说明见[源码与实验基线](../../docs/notes/compile/triton/guides/version_baseline.md)。

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/compile_kernels.py \
  --output examples/triton/runs/baseline

../artifacts/venvs/inductor-gpu/bin/python examples/triton/layout_stages.py \
  examples/triton/runs/baseline/col_read/kernel.ttir

../artifacts/venvs/inductor-gpu/bin/python examples/triton/one_pass.py
```

学习布局时先画出相邻 lane 的读取地址，再对照脚本输出。新的运行结果写入 `runs/`，正文选用的结果附输入、目标和实际运行方式。后续独立实现任务随对应章节给出。

## 完整课程配套实验

下面列出一组可独立运行的观察和三项源码实验。源码实验使用独立副本，按[修改指南](../../docs/notes/compile/triton/guides/local_changes.md)准备工具链和检查输入。

| 学习位置 | 文件 | 输入、动作与结果 |
|---|---|---|
| 语义 | [semantics_probe.py](./course/semantics_probe.py) | FP32 舍入、Softmax mask 单位元 |
| 布局 | [layout_model.py](./course/layout_model.py) | 坐标持有者、Linear 转换来源、bank 分布 |
| 地址分析 | [axis_model.py](./course/axis_model.py) | 三种索引数组的具体连续性与分组起点 |
| 流水 | [pipeline_model.py](./course/pipeline_model.py) | 指定迭代数的预取、等待、消费与槽复用 |
| 前端 | [frontend_probe.py](./course/frontend_probe.py) | 两个 BLOCK 特化的实际 TTIR |
| 显式布局 | [gluon_probe.py](./course/gluon_probe.py) | 相同算法、不同布局的 TTGIR/PTX |
| 单 Pass | [validate_course.py](./course/validate_course.py) | 两组真实 IR 的前后打印和结构检查 |
| 算法贯通 | [kernels.py](./course/kernels.py)、[observe.py](./course/observe.py) | Softmax、GEMM、在线 Attention 的编译及数值 |
| 性能选择 | [bench.py](./course/bench.py) | 多配置交替计时、资源与有用带宽 |
| T1 指针偏移合并 | [准备源码](./course/prepare_source.py)、[检查 IR](./course/validate_course.py) | 同时检查偏移值、地址链与返回关系 |
| T2 访存宽度 | [准备源码](./load_store/prepare_t2.py)、[检查 lowering](./load_store/check_t2.py) | 对照不同连续性与对齐条件下的实际访存宽度 |
| T3 归约通信 | [准备源码](./reduction/prepare_t3.py)、[检查 lowering](./reduction/check_t3.py) | 对照不同布局下的 lane 交换与跨 warp 通信 |
| 可选的 Python 推演 | [练习](./course/exercises/analysis_rules.py)、[检查函数](./course/check_exercises.py) | 只核对连续性与 XOR 距离。T2、T3 的编译器修改由上面两个原生实验检验。 |

以下命令从 blog 根目录运行，Python 环境中已安装固定版本 Triton/PyTorch：

```bash
python examples/triton/course/layout_model.py
python examples/triton/course/frontend_probe.py
python examples/triton/course/gluon_probe.py
python examples/triton/course/validate_course.py --ir
python examples/triton/course/observe.py --compile
TRITON_INTERPRET=1 python examples/triton/course/observe.py --check cpu
python examples/triton/course/observe.py --check cuda
python examples/triton/course/bench.py --rows 1024 --cols 1024 --rounds 5
```

前四个纯模型脚本仅需 Python 标准库；前端和 Gluon 离线编译需要编译工具链但无需 GPU 启动；GPU 检查和计时需要 CUDA 设备。原生工具默认按本工作区目录查找，也可用 `--triton-opt` 指定。

算法输入契约：Softmax 为连续 FP32 `[rows,N]`、N>0；GEMM 为连续 FP16 A/B，FP32 C；Attention 为连续单头 FP32 `[S,D]`、S>0、D 为二次幂。Attention 教学实现采用单 query 的向量归约，矩阵单元实现的源码导读见对应正文。

参考数据见 [results/course/README.md](./results/course/README.md)。新实验写入 `runs/course/`，本地缓存放入 `.cache/`。学习者文件保留 TODO，不随作者验证补齐答案。
