# Inductor 配套实验与参考结果

## 按阶段找规则，按问题看结果

| 入口 | 怎么读 |
|---|---|
| [pre_grad](./pre_grad/README.md)、[stages](./stages/README.md) | 先在图上定位改写，再沿调度、代码生成与缓存往下查 |
| [baseline](./baseline/inspect_model.py)、[fusion](./fusion/cases.py)、[reduction](./reduction/observe.py) | 分别从一次执行、中间值是否落地、一行归约如何展开入手。旧记录中的 U0、U1、U2 依次对应这三个目录 |
| [stack](./stack/compare_returns.py) | 改变函数要交给调用者的值，比较实际返回 |

这是带参考实现的对照包。想先自己做，单独复制 `fusion/exercises/` 或 `stages/exercises/` 中的文件。相邻的 `solutions/` 是自查用的参考，运行阶段实验的参考模式时需要它们。保留报告中采集时的名称与路径。


[Inductor 课程](../../../docs/notes/compile/pytorch-compiler/inductor/index.md)按七个编译阶段组织。`pre_grad/` 对应第一章，`stages/` 对应第二至七章。想从实际产物看一次优化，可以先读[实验与参考结果](../../../docs/notes/compile/pytorch-compiler/inductor/reference_results.md)，按问题查找 `baseline/` 的观测基准、`fusion/` 的物化与融合或 `reduction/` 的行归约。

在 `examples/pytorch-compiler/inductor` 运行 `python3 calls.py`，可以只用 Python 标准库解析 batch_small 的两份输出。先沿打印出的行号确认实参形状，再查看同目录的 `ir_post_fusion.txt`。脚本只统计给定包装程序中直接写出的调用点。重新生成这些文件需要下文的设备环境。

## 第一章　Pre-grad

[章节正文](../../../docs/notes/compile/pytorch-compiler/inductor/01_pre_grad.md)按阶段流程、Normalization Pass、分支批量化、split/cat、高效 Conv–BN安排阅读与任务。输入模型、规则观察脚本、GPU 对照脚本和结果都在 [pre_grad](pre_grad/README.md)。先按正文阅读并运行对应案例，再改变一个条件核对图与数值；完整环境与输出说明见该目录的 README。

## 第 ②—⑦ 章：阶段实验

[stages/README.md](stages/README.md)按章节列出脚本、案例和观察文件。CPU 的 `graphs.py` 对照 AOT/Post-grad 规则；`gpu.py` 观察 Attention、padding、视图、模板、峰值和运行存储；`codegen.py` 观察索引与真实调优候选；`cache.py` 比较不同进程的缓存。

每节先读原理，预测改写，再运行正文指定的小组。选定产物已存入 [stages/results/manifest.json](stages/results/manifest.json) 对应的目录，源码、数值、资源和测量记录可直接打开。

第 ②—⑦ 章各补充了一条具体源码判断路径；本轮局部实现集中在 AOT 保存策略和归约候选生成，使用 [stages/practice.py](stages/practice.py) 与 [练习文件](stages/exercises/local_policies.py)。其他章节沿正文推演判断并对照结果，更多改输入和旧 U1/U2 任务按需要选择。

## 从一次基准运行开始

1. 打开 [baseline/inspect_model.py](baseline/inspect_model.py)，先看 `Model.forward()` 和 `torch.compile()`。脚本使用三个长度为 4096 的 CUDA 输入，导出编译产物并对比 eager 的数值结果。
2. 阅读 [参考 FX 图](baseline/results/chain/fx_graph_readable.py)、[融合前 IR](baseline/results/chain/ir_pre_fusion.txt)、[融合后 IR](baseline/results/chain/ir_post_fusion.txt)和[生成代码](baseline/results/chain/output_code.py)，对应正文中的讲解。
3. 运行脚本，按打印的路径打开自己的结果。再修改 `forward()`，例如同时返回中间值与最终值，比较输出存储和融合节点。
4. 学到计时后，运行 [baseline/measure.py](baseline/measure.py)，对照[参考带宽报告](baseline/results/bandwidth/u0_report.json)，理解数据规模与缓存条件对测量的影响。

以下命令均从 **blog 仓库根目录**运行，`python` 应来自配置好的 GPU 环境：

```bash
python examples/pytorch-compiler/inductor/baseline/inspect_model.py
python examples/pytorch-compiler/inductor/baseline/measure.py
```

`inspect_model.py` 用于观察编译，不测量性能。`measure.py` 预热后重复计时，记录冷、热缓存条件下的拷贝表现及小算子开销。

## U1 实验与编译阶段

[GraphLowering](../../../docs/notes/compile/pytorch-compiler/inductor/04_lowering.md) 用前两组实验观察表达式如何变成调度器的输入。[Scheduler 的调度流程](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#flow)说明这些节点怎样排成执行顺序。各项融合的练习和快照按下表进入，[节点重排](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#peak-memory)补充 GPU 候选与峰值对照。

| 顺序 | 案例 | 当前要做什么 |
|---|---|---|
| 一：表达式与物化 | `chain/observable` 回顾；`reuse3/reuse5` 对照 | 在融合前 IR 中找到加法与消费者读取；按正文新增四输入案例，预测后验证 |
| 二：物化时机与重算成本 | `tone_box3x3_default/realized` | 比较重复计算、中间存储和耗时；尝试一种不同阈值 |
| [纵向融合](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#fusion) | `observable`、`stencil_observable`、`softmax_manual` | 比较读写索引、前后节点及最终代码；尝试改变返回值 |
| [横向融合策略](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#horizontal) | 检查器中的共享输入对照 | 改变共享数据量的筛选条件，比较数值、kernel 数和耗时 |
| [循环重排](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#loops)与[混合归约](../../../docs/notes/compile/pytorch-compiler/inductor/05_scheduler.md#mixed-reductions) | 转置读写、行和与列和 | 核对地址映射、部分和与汇总 |

`reuse4` 是四输入阈值练习。下表列出其余案例的用途。

| 问题 | 案例名 |
|---|---|
| 表达式组合与可观察的中间输出 | `chain`、`observable` |
| 复用和物化阈值 | `reuse3`、`reuse5` |
| 内联重算的代价 | `tone_box3x3_default`、`tone_box3x3_realized` |
| 逐元素计算与归约融合 | `softmax_manual`、`softmax_aten`、`rmsnorm_manual`、`rmsnorm_aten` |
| 不同归约方向 | `col_and_row_sums` |
| 循环重排与多偏移读取 | `transpose_consumer`、`transpose_no_reorder`、`stencil_observable` |

`linear_relu` 的程序和历史结果保留为矩阵乘贯通案例的库调用对照资料。

先读 [fusion/cases.py](fusion/cases.py)中对应的输入程序，再运行一组对照：

```bash
python examples/pytorch-compiler/inductor/fusion/observe.py chain observable
python examples/pytorch-compiler/inductor/fusion/observe.py reuse3 reuse5
python examples/pytorch-compiler/inductor/fusion/observe.py tone_box3x3_default tone_box3x3_realized
python examples/pytorch-compiler/inductor/fusion/observe.py observable stencil_observable softmax_manual
```

省略案例名会运行当前注册的全部案例。每次生成独立的 `fusion/runs/<时间与运行标识>/`，其中 `report.json` 汇总节点、kernel、数值检查后取得的耗时和有效带宽；每个案例的子目录保存 FX、IR 和生成代码。报告内的 `dir`、`output_code` 路径以该报告所在目录为基准。

已有的一组完整参考结果保存在 [fusion/results/report.json](fusion/results/report.json)。这份报告记录一次运行的输入、代码与测量条件。复测结果按运行目录单独保存。

## 独立练习

练习骨架是 [fusion/exercises/u1_fusion_choices.py](fusion/exercises/u1_fusion_choices.py)。其中的计数预测对应 GraphLowering，横向融合策略对应 Scheduler。使用 `--part 1` 单独检查计数预测，或用 `--part 2` 单独检查横向融合。省略 `--part` 会依次检查两项。

```bash
python examples/pytorch-compiler/inductor/fusion/check_u1_exercise.py \
  examples/pytorch-compiler/inductor/fusion/exercises/u1_fusion_choices.py
```

检查器读取显式指定的实现。`solutions/` 保存作者参考版本，供完成练习后的比较与维护验证使用；学习者文件中的 TODO 保持独立。

## 运行结果怎样保存

| 目录 | 用途 | Git / 网页发布 |
|---|---|---|
| 各单元的 `results/` | 选定的参考 IR、生成代码、原始测量报告及环境记录 | 随代码保存、发布 |
| 各单元的 `runs/` | 每次运行的输出 | 本地保留，Git 忽略 |
| `.cache/`、运行目录内的缓存 | Inductor / Triton 编译缓存 | 本地保留，Git 忽略 |

需要把一次新实验作为教材依据时，将相关的可读文件整理到 `results/<案例>/`，记录版本、设备、输入、编译选项、运行命令和验证状态。性能记录注明测量条件；保留数值原貌。已有参考快照保留生成时的源码与缓存路径注释，这些注释用于追溯原始运行；重新复现从本目录的实验脚本开始。

`common.py` 提供计时、IR 导出和摘要工具。输出中的 `*_GBps` 使用共同的任务输入/输出字节数除以时间，用来比较实现效率；实际 DRAM 吞吐量需要硬件计数器测量。

## U2：跟踪一个输出行

[归约代码生成一章](../../../docs/notes/compile/pytorch-compiler/inductor/06_kernel_codegen.md)中的行最大值实验固定计算 `x.amax(dim=1)`。从[短行](reduction/results/short/output_code.py)读到[长行](reduction/results/long/output_code.py)，再对照[实际启动配置](reduction/results/report.json)。对少量超长行，沿[拆分后的 IR](reduction/results/split/ir_pre_fusion.txt)追踪两层归约交接的张量。

在 blog 根目录运行以下命令可复现同形状对照：

```bash
python examples/pytorch-compiler/inductor/reduction/observe.py short short_loop
python examples/pytorch-compiler/inductor/reduction/observe.py split unsplit
```

[observe.py](reduction/observe.py) 也接受 `long`、`exercise`；省略案例名将执行六组。脚本逐行核对 eager、打印配置与中位耗时，并将每次结果保存到 `reduction/runs/`。

## 环境

已验证环境：Linux / WSL2，Python 3.12.4，PyTorch 2.14.1+cu126，Triton 3.8.0，RTX 4060 Laptop GPU。GPU 驱动需支持这套 CUDA 运行环境。单独克隆 blog 时，可在本目录建立虚拟环境：

```bash
python3.12 -m venv examples/pytorch-compiler/inductor/.venv
source examples/pytorch-compiler/inductor/.venv/bin/activate
python -m pip install -r examples/pytorch-compiler/inductor/requirements.txt
python -m pip check
```

本工作区已经配置好 GPU 环境，可以在 blog 根目录使用 `source ../artifacts/venvs/inductor-gpu/bin/activate`。同一实验的编译、正确性检查和计时保持相同的 grad mode；代码生成选项通过 `torch.compile(..., options=...)` 传入。

## 网站中的代码和结果

`npm run dev` 与 `npm run build` 会先运行 `scripts/publish-examples.mjs`，把脚本和 `results/` 中的可读文件复制到站点静态资源目录。网页可以通过 `/examples/pytorch-compiler/inductor/...` 访问这些文件；站点构建会加上 `/blog/` 部署前缀。发布脚本会跳过 `runs/`、缓存、虚拟环境和 Python 字节码。

教程 Markdown 中的链接相对指向本目录的真实文件，在 VS Code 中可直接打开；章节间链接保留 `.md` 后缀。VitePress 渲染时将实验链接转换为上述静态资源地址，将章节链接转换为网页地址。

正式维护的文件只有本目录这一份，`docs/public/examples/` 是自动生成且被 Git 忽略的发布副本。开发服务器启动后若修改了实验文件，可重新执行 `node scripts/publish-examples.mjs` 更新下载资源。
