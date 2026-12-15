# 构建与调试的可复现入口

这些脚本在CPU上运行编译器，使用工作区固定的Triton 3.8.0源码和工具。原生工具需要先按 `guides/source_build.md` 构建。

从工作区根目录运行：

```bash
artifacts/venvs/inductor-gpu/bin/python blog/examples/triton/tooling/inspect_environment.py
python3 blog/examples/triton/tooling/verify_tools.py
python3 blog/examples/triton/tooling/diagnose.py
artifacts/venvs/inductor-gpu/bin/python blog/examples/triton/tooling/dump_kernel.py \
  --out blog/examples/triton/runs/tooling/python --dump \
  2> /tmp/triton-python-passes.txt
```

- `inspect_environment.py`：记录实际导入的Python包/扩展、九份文件与源码的比较、原生工具身份及配置。
- `verify_tools.py`：运行canonicalizer与上游Combine的FileCheck，确认省去优化时输出检查会失败。
- `diagnose.py`：保留一条预期的类型错误，记录Combine与canonicalizer前后日志及四个正反例。
- `dump_kernel.py`：离线编译加一kernel；`--dump`设置IR打印和reproducer，三份阶段输入可用 `triton-opt 文件 --run-reproducer` 重放。

选定记录在 [环境](../results/tooling/environment.json)、[工具检查](../results/tooling/build/report.json)、[调试](../results/tooling/debug/report.json)和[阶段重放](../results/tooling/debug/replay.json)。重新运行的结果默认进入 `runs/tooling/`，不覆盖这些选定结果。源代码、类型错误和检查失败各自有明确用途，预期失败保留在诊断文件中。
