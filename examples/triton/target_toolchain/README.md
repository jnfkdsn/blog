# NVIDIA 目标工具链观察

固定 Triton3.8.0/c01b6774b1865984607d89d89d3a10833de92037，sm89。默认BLOCK256，4warp，运行参数scale/bias/n。

```bash
python blog/examples/triton/target_toolchain/observe.py --check
```

从工作区根目录、GPU Python环境运行。省略`--check`可离线编译。`--block 128 --check --out blog/examples/triton/target_toolchain/runs/block128`用于局部练习。

- `llvm_dialect.mlir`：make_llir完成MLIR管线后、translateModuleToLLVMIR之前的模块。
- `before_o3.llir` / `after_o3.llir`：LLVM优化调用的真实前后结果。脚本临时包装绑定方法，finally恢复；不修改上游。强制实际编译，避免缓存绕过取证点。
- `kernel.ttir/ttgir/llir/ptx`：完整编译器阶段输出。`kernel.llir`与after_o3内容相同。
- `kernel.sass.txt` / `resources.txt`：实际cubin经cuobjdump反汇编及资源报告。二进制放忽略的runs目录。
- `ptxas.txt`：使用该配置的实际flags重新汇编PTX，保留-v日志；report记录工具版本和规范化命令。
- 主测试两种收缩配置各6个长度，含零长度和尾部，精确整数结果及哨兵；每配置另测一组抵消输入。计数为14次GPU调用；零grid无设备工作。

这里只核对结果、资源和工具链变化，未做耗时比较。运行时章节继续追踪同一类签名的装载与参数传递。

## 单独观察 LLVM InstCombine

使用同一 LLVM 构建的 `opt`，对已保存的真实 `before_o3.llir` 执行一项 Pass：

```bash
python3 blog/examples/triton/target_toolchain/observe_llvm_pass.py
```

这是 CPU 上的离线变换，不需要 GPU。默认输出到本例 `runs/instcombine/`；`--opt` 可指定工具，`--input` 可指定修改后的 LLVM IR，`--out` 可指定结果目录。报告保存输入摘要和工具版本。发布的参考结果在 `../results/target_toolchain/instcombine/`，用于比较单项 Pass 与完整 O3，二者的输出分别标识。

## 地址优化归因与步长对照

`attribute_addresses.py` 使用原 `fusion_on/before_o3.llir`，仅改变 `pid × STRIDE` 的常量；局部布局仍有 256 个元素。默认比较 256、128、255 三种步长：

```bash
python3 blog/examples/triton/target_toolchain/attribute_addresses.py
```

默认从工作区 `artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin` 取得 `opt`、`llc`、`clang`。单独使用 blog 仓库时，通过 `--tools /path/to/matching-llvm/bin` 指定同一 LLVM 构建；固定 revision 为 `5f07f818b51b786b0a87b4e514882600ecba112f`。工具来源见课程的 `guides/source_build.md` 和 `guides/version_baseline.md`。此命令使用 Python 标准库，全部计算在 CPU 上完成。

每组输出到 `runs/attribution/stride*/`：

| 文件 | 输入和动作 |
|---|---|
| `before.llir` | 保存原 LLVM 模块，仅替换一处步长常量 |
| `after_instcombine.llir` | `opt -passes=instcombine -verify-each` 的真实结果 |
| `kernel.ptx` | 匹配 `llc` 将上述结果编译到 sm_89 / PTX 8.8；这条路径只运行单项 IR Pass，再进入目标代码生成 |
| `before_addresses.llir`、`after_instcombine_addresses.llir` | 从两个版本提取实际整数地址运算，把线程编号读取替换为函数参数，保留算术和标记；交给 Clang 以 O0 编译为主机函数 |
| `report.json`（父目录） | 输入/工具/输出摘要、命令和每组 1408 对输入的核对结果 |

主机函数输出两个带符号的元素下标，逐项对照 `i32(pid×stride+2t)` 和 `i32(pid×stride+2t+1)`；输入包含回绕边界。它检查的是整数地址切片，未执行 GPU 的 load/store。改变起点间隔可能造成 program 间区间重叠，完整 kernel 的设备执行仍使用原 `observe.py`。

正文练习使用相同入口：

```bash
python3 blog/examples/triton/target_toolchain/attribute_addresses.py \
  --strides 512 64 --out blog/examples/triton/target_toolchain/runs/strides512_64
```

### 实际 Triton O3 流水

使用已安装 Triton 3.8.0 的 Python，追加 `--capture-pipeline`：

```bash
artifacts/venvs/inductor-gpu/bin/python \
  blog/examples/triton/target_toolchain/attribute_addresses.py --capture-pipeline
```

此选项重新调用原 `observe.capture(BLOCK=256, fusion=True)`，通过 `LLVM_IR_ENABLE_DUMP=1` 记录实际 Pass 流水，并核对新生成的 pre-O3 输入与原参考输入的哈希一致。全量日志和缓存位于 `pipeline/runs/`；`pipeline/` 中保存首次 EarlyCSE、IPSCCP、InstCombine、Reassociate、GVN 的函数摘录，以及真实完整编译阶段产物。

函数摘录使用 `.txt`，用于阅读各 Pass 当时的结果；单独运行 `opt` 使用完整 `.llir` 文件。`--capture-pipeline` 同样只离线编译，不访问 GPU。

选定参考结果在 `../results/target_toolchain/attribution/`。完整 O3 的 PTX 与单项 InstCombine 后经 `llc` 生成的 PTX 分别保存，来源记录在各自报告中。原有 GPU 数值和资源结果保持在 `fusion_on/`、`fusion_off/`。
