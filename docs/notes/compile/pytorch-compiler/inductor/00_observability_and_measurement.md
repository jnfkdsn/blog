---
order: 1
title: U0：观察工具链与 GPU 带宽测量基准
updated: 2026-11-25
---

# U0：观察工具链与 GPU 带宽测量基准

研究编译器优化需要同时看清两件事：编译器对程序做了什么改写，以及改写后硬件实际省下了多少时间。本单元把后续各章共用的观察入口、计时口径和本机硬件基准固定下来。

各阶段的关系与优化位置见[Inductor 编译流程](./pipeline.md)。本章重点使用这些阶段留下的产物，并建立可比较的测量方法。

## 1. 从模型到编译产物

观察从自己写的模型开始。下面的 `forward()` 接收三个形状相同的 CUDA 张量，执行加法、ReLU 和乘法：

```python
class Model(torch.nn.Module):
    def forward(self, x, y, z):
        return torch.relu(x + y) * z
```

第一次调用编译后的模型时，Dynamo 捕获张量运算，AOT 处理得到交给 Inductor 的 FX 图。Inductor 将这些算子表示为计算体与存储访问，再由 Scheduler 组织和融合节点，最后生成准备输出、启动 kernel 的调用代码，以及 kernel 本身的源码。调试开关让编译器在这些阶段把内存中的对象打印成文件。

| 观察文件 | 来自哪个阶段 | 先读什么 |
|---|---|---|
| `fx_graph_readable.py` | 交给 Inductor 的 FX 图 | 张量操作、输入及返回值 |
| `fx_graph_transformed.py` | Inductor 图级变换后 | 哪些张量操作被改写 |
| `ir_pre_fusion.txt` | Scheduler 融合前 | 计算节点、输入输出依赖、循环体 |
| `ir_post_fusion.txt` | Scheduler 融合后 | 节点组合及其访问方式 |
| `output_code.py` | 代码生成后 | 输出分配、kernel 调用和计算代码 |

这里的 IR 是 Inductor 自己的内部表示，`pre/post` 指 Scheduler 融合前后。更早的 Lowering 已经可以组合表达式。开启 `trace.enabled` 后，PyTorch 自带的调试模块遍历调度节点，调用 `debug_str()`，将结果写入两份 IR 文件。Dynamo、AOT、各类图变换和设备编译还提供其他观察点，入口集中在[流程导读的导出说明](./pipeline.md#exports)。

### 运行自己的模型

完整的 [inspect_model.py](../../../../../examples/pytorch-compiler/inductor/baseline/inspect_model.py) 与正文保存在同一个仓库。它准备三个长度为 4096 的输入，编译后比较数值，再打印产物路径。核心开关是：

```python
compiled = torch.compile(
    model,
    backend="inductor",
    fullgraph=True,
    options={"trace.enabled": True, "trace.debug_dir": str(output)},
)
actual = compiled(*inputs)  # 首次调用触发编译与执行
```

在已经激活 GPU Python 环境的终端中，从 **blog 仓库根目录**运行：

```bash
python examples/pytorch-compiler/inductor/baseline/inspect_model.py
```

脚本会创建 `examples/pytorch-compiler/inductor/baseline/runs/<时间>/`。每轮使用独立编译缓存并关闭 FX 图缓存，便于稳定取得这次编译的产物。运行记录留在 `runs/`；下方用于阅读的选定结果保存在同仓库的 `results/`，随网页一起发布。环境配置与更多运行入口见[实验与参考结果](./reference_results.md)。

### 按数据流阅读一个节点

打开这次例子的[融合前 IR](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/ir_pre_fusion.txt)，它只有一个顶层节点：

```text
op0: SchedulerNode(ComputedBuffer)
op0.writes = [MemoryDep('buf0', d0, {d0: 4096})]
```

`op0` 是待调度的计算节点；`buf0` 是它产生的输出；`d0` 是写入位置，范围大小为 4096。继续向下看，输入依赖列出三个 `arg`，`FixedLayout` 记录形状与步长，`op0_loop_body` 展示怎样计算每个位置的结果。省略重复的取下标步骤并重命名局部变量后，计算体可读作：

```python
vx = ops.load("arg0_1", p)
vy = ops.load("arg1_1", p)
a = ops.add(vx, vy)
b = ops.relu(a)
vz = ops.load("arg2_1", p)
r = ops.mul(b, vz)
ops.store("buf0", p, r)
```

加法、ReLU 和乘法在进入 Scheduler 时已经处于同一个计算体。[融合后 IR](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/ir_post_fusion.txt)仍只有一个节点；[生成代码](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/output_code.py)则把这段计算写成一个 Triton kernel，并生成分配 `buf0`、调用 kernel、返回输出的 Python 包装。Python 包装在宿主端执行，Triton 源码继续编译为 GPU 代码。

后续遇到 `op0_op1: FusedSchedulerNode(...)` 时，下面的 `.snodes[0]` 等条目列出组内子节点。先看顶层调度组，再看组内计算。想追踪一次融合为什么被接受或拒绝，可再启用 `TORCH_LOGS="fusion"` 查看候选及 `WhyNoFuse` 记录。

第一次修改只需让 `forward()` 同时返回中间值和最终值：

```python
a = torch.relu(x + y)
return a, a * z
```

重新运行后，比较 FX 返回值、融合前后节点、输出 buffer 和 store 的变化。这四处信息把原程序与编译器生成的实现联系起来。

## 2. 重编译时配置从哪里来

实验经常需要修改 Inductor 配置项（如 `realize_opcount_threshold`）并测量修改前后的性能。下面这段代码在 `no_grad` 中编译并记录 IR，随后在普通模式下计时：

```python
with torch._inductor.config.patch({"realize_opcount_threshold": 8}):
    compiled = torch.compile(fn, fullgraph=True)
    with torch.no_grad():
        compiled(x)          # 第一次编译：阈值为 8，IR dump 显示 2 个 kernel

bench_ms(compiled, x)        # 实测 4.46 ms，与默认配置相同
```

`TORCH_LOGS="recompiles"` 给出了原因：

```text
Recompiling function f
    triggered by the following guard failure(s):
    - 0/0: GLOBAL_STATE changed: grad_mode
```

Dynamo 的 guards 记录了编译时的全局状态，其中包括 grad mode。计时调用处在普通模式，guard 失败，Dynamo 重新编译；这次编译读取的是**此刻生效的**全局配置，`config.patch` 已经退出，于是得到默认配置的 1 个 kernel。

退出 `config.patch` 本身不会触发重编译。同一函数在相同 grad mode 下编译和计时，退出 patch 后仍执行阈值为 8 的版本（实测 1.18 ms）。问题出在“之后任何一次重编译”都会丢失临时配置；形状变化、grad mode 变化都会引起重编译。

因此实验脚本遵守两条规则：

1. 影响代码生成的配置通过 `torch.compile(fn, fullgraph=True, options={...})` 传入。`options` 绑定在这个编译后端上，之后的重编译也使用同一组配置。
2. 编译、记录 IR、检查数值和计时使用同一种 grad mode，让 IR dump 对应的正是被计时的那份代码。

`trace.enabled` 与 `trace.debug_dir` 只控制调试输出，可以放在外层 `config.patch` 中。

## 3. L2 热缓存对小张量计时的干扰

本机 RTX 4060 Laptop GPU 配备 **32 MiB L2 Cache**。如果在循环中反复对同一个几兆字节的张量记 CUDA Event 时间，输入数据会常驻 L2，测出的数据率反映的是片上缓存带宽而非显存（DRAM）带宽。

`triton.testing.do_bench` 在每次测量迭代前会清零一块 256 MB 缓冲区以冲刷 L2 Cache。下表对比同一张量拷贝 `y.copy_(x)`（读一份 `x`、写一份 `y`，传输量为张量体积的 2 倍）在冲刷 L2（Cold）与紧循环复测（Warm）下的实测带宽：

| 单张量体积 | 单次总读写量 | Cold 带宽（冲刷 L2） | Warm 带宽（紧循环） |
|---:|---:|---:|---:|
| 1 MiB | 2.1 MB | 120.5 GB/s | 346.8 GB/s |
| 4 MiB | 8.4 MB | 163.8 GB/s | 422.8 GB/s |
| 16 MiB | 33.6 MB | 206.0 GB/s | **733.3 GB/s** |
| 32 MiB | 67.1 MB | 208.1 GB/s | 214.9 GB/s |
| **64 MiB** | **134.2 MB** | **210.1 GB/s** | **213.6 GB/s** |
| 256 MiB | 536.9 MB | 212.3 GB/s | 213.4 GB/s |
| 1024 MiB | 2147.5 MB | 209.5 GB/s | 204.6 GB/s |

当单张量为 16 MiB（输入输出共 32 MiB，恰好装入 L2）时，未冲刷缓存的表观带宽高达 `733.3 GB/s`，是真实显存带宽的 3.5 倍；当单张量达到 **64 MiB**（输入输出共 128 MiB，远超 32 MiB L2）时，冷热测量收敛到 **`210.1 GB/s`**。

这张表来自一次完整运行。同一天的另外两次运行中，64 MiB 的 cold 带宽在 205—224 GB/s 之间；128 MiB 以上的张量曾稳定落在 168—182 GB/s，原因尚未定位（可能与笔记本功耗状态或 WSL 下的大块显存映射有关，未验证）。1 MiB 的 warm 数值也在两次运行间从 63 GB/s 变到 347 GB/s，这一档主要受启动开销支配。因此跨运行比较时以同一次运行内的相对比值为准，单次绝对值约有 ±10% 的波动。

后续单元统一使用 **64 MiB**（`16,777,216` 个 `float32` 元素，如一维 `2^24`、二维 `16384 × 1024` 或 `4096 × 4096`）作为带宽型算子的标准输入规模，并以 **`210 GB/s`** 作为本机可达到的显存带宽参照线。

在同一设备上，对单元素张量执行 1 次空载逐元素算子的中位耗时为 **`5.1 us`**，从 Python 连续发起 10 次独立小算子的总耗时为 **`92.2 us`**。小规模输入主要受启动与调度开销支配（见[运行集成](./coverage.md#runtime)），大规模输入主要受显存读写趟数与计算量支配（见[Lowering](./coverage.md#lowering)、[Scheduler](./coverage.md#scheduler) 和[代码生成](./coverage.md#codegen)规划）。

## 4. 耗时、任务有效带宽与实际访存

比较实现时先记录耗时与加速比，再解释计算和访存的变化。为了对同一任务作归一化比较，本专题把“各输入读一次、各输出写一次”的字节数作为基准，脚本中沿用 `min_bytes` 字段名：

```text
按任务数据量归一化的有效带宽 (GB/s)
    = 基准字节数 / (中位耗时毫秒 × 0.001) / 1e9
```

对于 `chain(x, y, z) = relu(x + y) * z`，三个输入和一个输出各为 64 MiB，任务基准为 `4 × 64 MiB = 256 MiB ≈ 268.4 MB`。eager 分别写出、读回加法和 ReLU 的中间结果，按程序请求的张量读写统计约为 512 MiB；融合后约为 256 MiB。

假设 eager 用时 2.68 ms，融合后用时 1.34 ms，两个口径给出不同的信息：

| 统计口径 | eager | 融合后 | 解释 |
|---|---:|---:|---|
| 各自实现请求的读写量 / 时间 | 约 200 GB/s | 约 200 GB/s | 两种实现搬运数据的速度接近 |
| 共同任务基准 / 时间 | 约 100 GB/s | 约 200 GB/s | 融合后用一半时间完成同一任务 |

这组时间用于说明口径。实际测量保存在[参考报告](../../../../../examples/pytorch-compiler/inductor/fusion/results/report.json)。编译版本少搬运中间数据，完成任务更快；即使两种实现的硬件带宽利用率接近，也能产生加速。

实际经过 DRAM 的字节数还受缓存和内存事务影响，应通过硬件计数器测量。任务有效带宽用于比较实现效率，拷贝基准用于提供数量级参照；分析硬件是否饱和时，再结合 DRAM 吞吐量等指标。NVIDIA 的[访存吞吐量说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-reported-by-visual-profiler)区分了请求流量与实际内存吞吐量。

## 阅读自查

1. 为什么单张量设为 8 MiB 且使用普通 CUDA Event 循环计时时，融合算子测出的“加速比”可能严重失真？
2. 在对比两组 `torch._inductor.config` 参数时，怎样确认第二次 `bench_ms` 运行的确实是修改参数后的 kernel，而非触发 guard 失败重编出的默认 kernel？

## 验证范围

带宽表保留原作者在 WSL2 + NVIDIA GeForce RTX 4060 Laptop GPU（Driver `566.26`）、Python `3.12.4`、PyTorch `2.14.1+cu126`、Triton `3.8.0` 环境中的实测结果，原始数据已随本仓库保存为[带宽报告](../../../../../examples/pytorch-compiler/inductor/baseline/results/bandwidth/u0_report.json)。当前复现入口是 [baseline/measure.py](../../../../../examples/pytorch-compiler/inductor/baseline/measure.py)。长度 4096 的模型观察示例另有[运行记录](../../../../../examples/pytorch-compiler/inductor/baseline/results/chain/run_info.json)，用于核对 FX、IR 与生成代码。

沿编译顺序阅读，下一步是[Pre-grad 的高层图改写](./01_pre_grad.md)。
