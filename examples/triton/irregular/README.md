# 稀疏与不规则计算实验

教材入口：[十一章阅读顺序](../../../docs/notes/compile/triton/irregular/index.md)。正文直接给出关键代码和结果，本目录用于改变输入、复现和完成局部任务。

## 环境与路径

已验证：PyTorch 2.14.1+cu126、Triton 3.8.0，RTX 4060 Laptop（sm_89）；源码 commit `c01b6774b1865984607d89d89d3a10833de92037`。

下面命令从 **blog 仓库根目录**执行，使用已安装上述依赖的 Python。当前工作区环境可在 blog 根目录激活：

```bash
source ../artifacts/venvs/inductor-gpu/bin/activate
```

脚本默认把新输出放到 `examples/triton/runs/irregular/`；网页引用的选定结果位于 `examples/triton/results/irregular/`。`--output` 可以指定自己的位置，复现时保留原参考结果，便于比较。

## 按章运行

| 章节 | 入口 | 观察与检查 |
|---|---|---|
| 01 | [验证程序](./model.py)与[模型定义](../../shared/models/mini_decoder.py) | 完整 Decoder、缓存/整段一致、因果前缀、FFN 行独立 |
| 02 | [moe.py](./moe.py) | token 与 expert 两种顺序、输入/路由/权重梯度 |
| 03 | [indexing.py](./indexing.py) | gather 多维坐标、重复 scatter_add、梯度和排列 |
| 04 | [routing.py](./routing.py)、[observe_dispatch.py](./observe_dispatch.py) | 双向映射及容量推演、GPU 分发与合并 |
| 05 | [observe_indirect.py](./observe_indirect.py) | 连续/间接/整行/块内 gather 的 IR、PTX、SASS |
| 06 | [observe_grouped.py](./observe_grouped.py) | 动态组、尾块、worker 对照、间接输入 |
| 07 | [block_sparse.py](./block_sparse.py) | BSR SpMM 与 MoE 稀疏表示的等价关系 |
| 08 | [observe_layer.py](./observe_layer.py) | 完整层、改变输入后 Graph 重放、整层与分项时间 |
| 09 | [modern_moe.py](./modern_moe.py)、[routing_gradients.py](./routing_gradients.py) | CPU 细分/共享专家、选择偏置、分组 top-k；解析/自动微分/差分梯度，细分成本 |
| 10 | [expert_parallel.py](./expert_parallel.py) | CPU/Gloo 四进程实际变长交换、逆映射、五种路由与数值 |
| 10–11 | [ep_protocol.py](./ep_protocol.py) | CPU 有限槽位协议/错误轨迹、容量、tile 覆盖、通信量与流水成本模型 |

前四份参考脚本在 CPU 上运行：

```bash
python examples/triton/irregular/model.py
python examples/triton/irregular/moe.py
python examples/triton/irregular/indexing.py
python examples/triton/irregular/routing.py
python examples/triton/irregular/block_sparse.py --cpu-only
```

GPU 实验顺序执行，进行计时时停止其他 GPU 负载：

```bash
python examples/triton/irregular/observe_dispatch.py
python examples/triton/irregular/observe_indirect.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt
python examples/triton/irregular/observe_grouped.py
python examples/triton/irregular/block_sparse.py
python examples/triton/irregular/observe_layer.py
```

`--triton-opt` 用于第五章额外的孤立 Pass 对照。省略它仍生成完整 JIT 编译产物并执行数值检查。`observe_layer.py --no-timing` 仅检查正确性和变化输入的重放。

现代路由与专家并行使用 CPU，无需 CUDA 设备：

```bash
python examples/triton/irregular/modern_moe.py
python examples/triton/irregular/routing_gradients.py
GLOO_SOCKET_IFNAME=lo python examples/triton/irregular/expert_parallel.py
python examples/triton/irregular/ep_protocol.py
```

`expert_parallel.py` 启动本机四个进程，使用回环网络；也支持 `--world-size 2`。使用隔离环境时，需要允许本机进程间 socket 通信。实验核对数值和身份映射，不测 GPU 网络性能。临时 rendezvous 文件自动清理。`ep_protocol.py` 只运行有限事件模型，并读取已保存的四进程报告计算去重 payload，无需 socket 或 GPU。

外部源码固定为 DeepSeek-V3 `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`、DeepEP V2.6 `091d508330867de3e77c00c2c1afda14bb6e1219`，任务块表对照使用 vLLM `v0.8.5`。DeepEP 只做源码契约对照，未安装或在设备运行；其接口与硬件条件沿用上述版本。

第十一章另对照 Flux `19831ca2d820e3e782ed1d15d8b52d0898b78b26` 与 Triton-distributed `5faca681ba50fd6ac5fc7e99db6b885cdd0add2b`。Gin 内存契约引用 NCCL 2.31.2 归档文档，DeepEP 自身的最低依赖以其 V2.6 README 为准；Ascend Hccl 编排引用 CANN 8.0.RC3。未安装这些分布式库；选定的协议报告为 CPU 模型，流水时间为抽象单位。

## 文件怎样交接

- [dispatch_kernels.py](./dispatch_kernels.py)：计数、前缀、原子预约、pack 与输出独占 combine。输入 ids 由 top-k 保证处于 `[0,E)`。
- [grouped.py](./grouped.py)：共享 K/N 的动态 M 分组 GEMM，支持 packed 和间接读取输入。
- [layer.py](./layer.py)：准备权重与存储，连接路由、分发、投影、激活和合并；对象复用输出，保存旧结果使用 `.clone()`。
- [bench.py](./bench.py)：预热、每张图多次调用、六轮交替顺序的 CUDA Graph 事件计时。输入和工作集复用；结果单位为每次调用的微秒。

基准没有采集 NCU 计数器。正文中的逻辑访问量来自算法推导，SASS 来自真实 cubin 反汇编，时间来自独立计时。各自支持的判断在正文中分别展开。

原 GPU 教学 kernel 的 counts、P/inverse 与多项元素偏移使用 int32；输入 expert_id 必须在 `[0,E)`，任务计数及带尾部的地址算术必须处于有符号 32 位范围。大规模移植先核对乘积范围，再整体提升相关索引为 int64。此轮保留原 JIT 实现与性能快照。

## 两项局部任务

编辑 [exercises.py](./exercises.py)，按第八章的契约分别完成合并与任务编号：

```bash
python examples/triton/irregular/check_exercises.py --part 1
python examples/triton/irregular/check_exercises.py --part 2
```

两部分可以独立检查。`--reference` 供作者核验检查器，使用独立参考实现，不修改学习者 TODO。当前参考路径分别通过 24、30 组检查。

## 选定结果

[小模型](../results/irregular/model.json) · [MoE 语义](../results/irregular/moe.json) · [索引](../results/irregular/indexing.json) · [排列](../results/irregular/routing.json) · [分发 GPU](../results/irregular/dispatch_gpu.json) · [间接访存](../results/irregular/indirect/report.json) · [Grouped GEMM](../results/irregular/grouped/report.json) · [块稀疏](../results/irregular/sparse/report.json) · [完整 MoE](../results/irregular/layer/report.json)

完整 MoE 采用本目录的教学 kernel，便于替换一个模块并追踪结果。实现覆盖单卡前向；第七章的 GPU 结果覆盖 BSR DSD 乘法，宽稀疏 MoE 的 SDD/DSD 等价由 CPU 参考核对。

新增：[现代 MoE 语义](../results/irregular/modern_moe.json) · [四进程 EP](../results/irregular/expert_parallel.json)。前者为 FP64 CPU 参考，后者为实际 Gloo 通信；两者与前八章的 GPU 编译产物和计时分别记录。

深度补充：[路由梯度与粒度](../results/irregular/routing_gradients.json) · [槽位协议、容量与通信成本](../results/irregular/ep_protocol.json)。两个脚本默认输出到 `runs/irregular/`；修改协议或公式后可与这些选定结果比较。
