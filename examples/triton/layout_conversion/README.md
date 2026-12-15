# 布局转换的原生 lowering 观察

对应[布局转换的通信与成本](../../../docs/notes/compile/triton/layouts/conversions.md)。使用固定的 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`；工具准备见[源码构建](../../../docs/notes/compile/triton/guides/source_build.md)。实验离线生成 `sm_89` LLVM/PTX，无需访问 GPU。

从 blog 根目录、已激活的 Triton 3.8.0 环境运行：

```bash
python examples/triton/layout_conversion/observe.py
python examples/triton/layout_conversion/observe.py thread warp
```

默认使用工作区 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`，可用 `--triton-opt /path/to/triton-opt` 指定匹配版本的工具。脚本调用原生 `toLinearLayout`、`LinearLayout`、shared allocation、TritonGPU-to-LLVM 和 NVIDIA 后端。

输入都是单 CTA 的 `Y[i,j] = X[i,j]` copy kernel：X/Y 是独立、至少容纳全部元素的连续行主序 `f32` 数组，基址具有 16 字节对齐。代码固定了完整有效形状，未加入边界 mask。此次仅编译，未分配这些设备数组或启动 kernel。

| 输入 | 观察内容 |
|---|---|
| `thread.mlir` | 同一线程四个局部值的重新排列 |
| `warp.mlir` | 相邻 lane 之间的选择与 shuffle |
| `shared.mlir` | 两个 warp 经 shared 交换；地址与 CTA 屏障 |
| `warp_shared.mlir` | 同一 warp 的复杂转换选择 shared；warp 屏障 |

所有输入都从指定 TTGIR 直接进入 LLVM/工具链阶段。这样可以保持待研究的编码，观察这条转换自身的 lowering；正常 DSL 编译中此前的布局优化可能消去或移动转换。

输出默认保存在被忽略的 `examples/triton/runs/layout_conversion/`，每组单独一个目录：

| 文件 | 含义 |
|---|---|
| `input.mlir` | 本次完整输入 |
| `mapping.txt` / `mapping.json` | 目标执行位置、逻辑元素和源执行位置，逐位置验证两端逻辑坐标相同 |
| `layouts.txt` | 原生源/目标基向量及来源映射 |
| `allocated.mlir` | shared 分配后的 IR，含容量与偏移 |
| `lowered.mlir` | 原生 lowering 后的 LLVM/NVVM dialect |
| `conversion_only.mlir` / `conversion_lowered.mlir` | 小型设备函数，分离索引构造与转换本身，观察每线程值重组 |
| `kernel.llir.txt` / `kernel.ptx.txt` | 完整 copy kernel 经 NVIDIA 后端生成的 LLVM IR / PTX |
| `summary.txt` / `report.json` | 通信指令、shared 容量、输入/工具/脚本哈希及实际命令 |

原生 `lowered.mlir` 停在所列的两个 Pass 后；后端编译继续运行 LLVM 优化等步骤，所以其 SSA 编号、局部代码形式与 `kernel.llir.txt` 可以不同。

复制一个输入并修改后，用相同入口观察：

```bash
python examples/triton/layout_conversion/observe.py \
  --input examples/triton/runs/layout_conversion/edited.mlir \
  --output examples/triton/runs/layout_conversion/edited-result
```

观察器接受本目录格式的静态二维 `f32` Blocked 转换，保留 `#src`、`#dst` 名称和显式 module warp 数。它用于这些局部修改，并非任意 TTGIR 的通用分析器。源码报错、非法编码或编译失败会直接停止。

正文选定结果保存在 [`results/layout_conversion`](../results/layout_conversion/)。其中 `shared_repeated/input.mlir` 是保持两种 shared 案例编码、将形状扩大为 `512×2` 的对照输入，展示 2048 字节临时区的分批复用。复现时用 `--input` 指向它，输出到 `runs/`，保留选定参考结果。计数是 PTX 静态指令数，未包含设备数值或性能测试。
