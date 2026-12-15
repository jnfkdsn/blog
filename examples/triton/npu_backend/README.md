# NPU 后端源码与测试对照

对应正文：`docs/notes/compile/triton/backends/npu.md`。这里保留三个完整上游测试，读取它们的输入与 FileCheck 预期，串起地址规范化、空间推断和流水线同步。

从工作区根目录运行：

```bash
python3 blog/examples/triton/npu_backend/inspect_sources.py \
  --out blog/examples/triton/runs/npu_backend
```

脚本检查两个 checkout 的 commit，读取适配 Pass 的注册顺序，核对 HFusion 中 Triton kernel 的分支，并独立枚举单位维 stride 和连续 mask 的地址关系。`--triton-ascend`、`--npu-ir` 可以指定源码位置。

| 文件 | 固定来源 | 阅读内容 |
|---|---|---|
| [legal_stride.mlir](../results/npu_backend/legal_stride.mlir) | Triton-Ascend `2badfc89e70a9b7a5e88463a116c2feddce4b101` | `4×1` 视图中 `[4,0]` 与 `[4,1]` 的地址等价 |
| [infer_scope.mlir](../results/npu_backend/infer_scope.mlir) | AscendNPU-IR `37c6ebc33d1789500014e6a7b2b62164b3cb566b` | 矩阵输入与输出的空间要求怎样穿过循环和视图 |
| [inject_sync.mlir](../results/npu_backend/inject_sync.mlir) | 同上 | 读写依赖怎样要求 MTE2、V、MTE3 之间的完成关系 |

[report.json](../results/npu_backend/report.json)记录原始相对路径、SHA-256、推演结果与执行范围。这里的 `.mlir` 是上游测试输入和预期，未运行 NPU Pass。拿到匹配的 `bishengir-opt` 后，可执行测试首行 `RUN` 对应的命令；实际设备检查还需要兼容的工具链、CANN 和设备。

上游测试分别保留 [Triton-Ascend 许可](./LICENSE-triton-ascend.txt)与 [AscendNPU-IR 许可](./LICENSE-AscendNPU-IR.txt)。本目录的核对脚本不修改上游源码。
