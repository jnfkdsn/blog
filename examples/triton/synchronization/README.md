# 同步分析与异步完成观察

固定 Triton 3.8.0、sm_89。输入是完整指针kernel：把x搬入shared，经另一线程布局读取旧值；覆盖shared为7，再读取新值，分别写到两个输出。mask保护尾部。

从blog根目录、GPU课程环境执行：

```bash
python examples/triton/synchronization/observe.py --check
```

省略`--check`只运行原生分析和离线目标编译。六组结果包含普通读写、连续读取、已有屏障、async_copy+wait，以及两个wait相邻/被访存隔开。每组`before.mlir`与`after.mlir`展示实际同步插入；`kernel.llir`、`kernel.ptx`和`instructions.txt`展示降低结果。直接从TTGIR进入LLVM/toolchain，保留所研究的操作。

每组设备检查长度1/17/128/129/257及输出尾部16元素哨兵。普通路径两个输出为x和7；read_read路径两个输出均为x。未进行性能测量。`loop.mlir`额外观察循环回边，只做静态分析。

- `--input`可以使用修改后的input.mlir。
- `--separate-with arithmetic`将两个wait之间的load换成无副作用的整数加法。
- `--out`保存实验的独立结果；`--opt`指定原生工具。

不要删除wait后运行异步变体；该修改会破坏复制完成条件。

控制流的独立静态观察：

```bash
python examples/triton/synchronization/observe_control_flow.py
```

`branch.mlir` 在两个分支写入同一 shared 区域，合流后读取；`loop_backedge.mlir` 在循环外先同步，再观察回边仍要求保留的循环体屏障。结果默认写到本地 `runs/control_flow`，可用 `--out` 改变目录。两例只检查编译器的静态分析，未运行 GPU；分支的语义推演假设条件在 CTA 内一致。
