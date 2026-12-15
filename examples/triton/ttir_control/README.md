# TTIR 的 Region 协议

`observe.py` 包含行/列归约、多值 argmax、循环携带状态、运行时分支和两个编译期分支版本。全部实现和关键 IR 在正文中讲解。

在 blog 根目录、Triton 3.8.0 环境下运行：

```bash
python examples/triton/ttir_control/observe.py
python examples/triton/ttir_control/observe.py --check
```

第一条离线编译 SM89 产物，保存在 `examples/triton/runs/ttir_control/`；第二条还在 SM89 GPU 上核对 13 组数值。两条均支持 `--output /path/to/results`。TTIR/TTGIR 去除调试位置标记，保留实际操作和类型；LLVM/PTX 是对应编译输出。

正文练习可复制脚本后修改 `carried` 或多值合并函数，并同步修改数值预期。主例参考产物保存在 `../results/ttir_control/`，不在参考目录中运行自己的变体。
