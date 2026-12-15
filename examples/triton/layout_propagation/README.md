# 布局传播、转换消除与重算

正文位于 [布局传播、转换消除与重算](../../../docs/notes/compile/triton/analysis/layout_propagation.md)。这些输入用于观察一次原生 `tritongpu-remove-layout-conversions` 的选择，配套结果放在 [results/layout_propagation](../results/layout_propagation/)。

## 输入与观察内容

| 输入 | 观察内容 |
|---|---|
| `forward.mlir` | load → 转换 → 加一 → 转回 → store；传播后消除两次转换 |
| `boundary.mlir` | load、store 使用不同布局，加法移动后仍保留一次转换 |
| `conflict.mlir` | 两个张量参数提供不同候选，观察候选顺序与出口约束 |
| `remat_range.mlir` | 为两个布局各生成一份 `range + base`，替代跨线程交换 |
| `cost_sin3.mlir` / `cost_sin4.mlir` | 同时返回两个布局的结果，用 sin 链长度改变重算成本 |
| `extension.mlir` | 将转换移到 `f16 → f32` 之前，观察 shared 临时区变化 |
| `loop.mlir` | 同时调整循环初值、参数、yield 与结果的布局 |

`forward`、`boundary` 是指针输入的 kernel，假设 X、Y 为两个独立、16 字节对齐、至少 64 个 `f32` 元素的数组。其余函数具有张量参数或返回值，用于原生 IR 测试；公共可见性保留它们的可观察返回值。

## 运行

固定源码为 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`。在 blog 根目录使用课程 GPU Python 环境运行；本实验仅编译，不访问 GPU。

```bash
python examples/triton/layout_propagation/observe.py \
  --input examples/triton/layout_propagation/forward.mlir \
  --output examples/triton/runs/layout_propagation/forward --lower
```

默认使用工作区 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`，可通过 `--triton-opt` 指定同版本工具。构建方法见[源码与工具构建](../../../docs/notes/compile/triton/guides/source_build.md)。

观察张量测试函数时去掉 `--lower`：

```bash
python examples/triton/layout_propagation/observe.py \
  --input examples/triton/layout_propagation/cost_sin4.mlir \
  --output examples/triton/runs/layout_propagation/cost_sin4
```

脚本会直接打印 IR 差异，并保存：

- `input.mlir`：输入副本。
- `before.mlir` / `after.mlir`：解析打印后的原 IR 与单 Pass 输出，均经过 verifier。
- `changes.diff.txt`：完整差异。
- `before.allocated.mlir` / `after.allocated.mlir`：随后执行 NVIDIA shared 分配的输出。
- `report.json`：命令、输入和工具哈希、选定操作计数、shared 字节数。
- 使用 `--lower` 时，还保存前后两套 `*.llir.txt` / `*.ptx.txt`，目标为 `sm_89`。

离线 lowering 直接从这两份 TTGIR 进入 LLVM/目标工具链，保留待比较的布局选择。计数、容量和生成指令是编译结果；参考结果没有 GPU 数值或性能测量。

## 修改练习

将 `cost_sin4.mlir` 或 `conflict.mlir` 的副本放在 `examples/triton/runs/layout_propagation/`，按正文两道题进行有限修改，再通过同一入口观察。参考结果保持不变，自己的产物保存到 `runs/`。
