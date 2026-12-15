---
order: 10
title: 构建 triton-opt 与运行单 Pass
---

# 构建 triton-opt 与运行单 Pass

`triton-opt` 读取 MLIR 文件，运行指定的 Triton 或 MLIR Pass，再打印转换后的 IR。修改 TTIR Pattern 或布局规则后，可以直接用它检查变化。这个入口适合观察单项编译变换，也便于用正反例定位问题。

源码固定为 Triton 3.8.0，commit `c01b6774b1865984607d89d89d3a10833de92037`。其构建脚本按照 `cmake/llvm-info.json` 下载匹配的预编译 LLVM；对应 LLVM commit 为 `5f07f818b51b786b0a87b4e514882600ecba112f`。[上游构建说明](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/README.md#install-from-source)

这套工具已经从固定源码构建。2026-12-02 重新执行增量构建、下方两组 FileCheck，以及一个故意省去优化的检查反例；[实际命令与结果](../../../../../examples/triton/results/tooling/build/report.json)保留了工具哈希。首次完整构建仍见[基线记录的 native_build 字段](../../../../../examples/triton/baseline.json)。

## 1. 配置和构建

以下命令从工作区根目录运行。源码位于 `upstream/triton-3.8.0/`，构建输出和下载的依赖分别放在 `artifacts/builds/`、`artifacts/cache/`。需要 CMake、Ninja、Clang 和 Python 3；本地工具与版本状态见[版本基线](./version_baseline.md)。

```bash
cmake -S upstream/triton-3.8.0 \
  -B artifacts/builds/triton-3.8.0-opt \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DTRITON_BUILD_PYTHON_MODULE=OFF \
  -DTRITON_BUILD_PROTON=OFF \
  -DTRITON_BUILD_UT=OFF \
  '-DTRITON_CODEGEN_BACKENDS=nvidia;amd' \
  -DTRITON_VERSION=3.8.0 \
  -DTRITON_CACHE_PATH="$PWD/artifacts/cache/triton-build"

cmake --build artifacts/builds/triton-3.8.0-opt \
  --target triton-opt --parallel 2
```

CMake 首次配置会下载该版本需要的 LLVM 和 JSON 头文件，并核对 LLVM 压缩包的哈希。随后 Ninja 编译 Triton 的方言、分析、变换和工具入口，生成 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`。`--parallel 2` 控制同时编译的任务数。

`-S` 指向需要编译的源码，`-B` 保存生成文件、目标文件和二进制。同一份源码可以有多个构建目录；不同练习使用各自的源码副本与构建目录。改完 C++ 后再次执行 `cmake --build`，Ninja 会根据依赖重建受影响的部分。没有变化时，本次增量构建输出 `ninja: no work to do.`。

这里同时启用 NVIDIA 与 AMD 后端。该版本的独立工具还链接 AMD 分析和 Proton 方言相关组件，需要相应的生成头文件与库。构建这些编译器组件使用主机 CPU；学习 NVIDIA 路径时仍按 `sm_89` 生成实验代码。

这套配置构建命令行工具。Python 的 kernel 编译仍使用现有环境中的安装包；后续修改需要经过 `@triton.jit` 验证时，还要构建并加载对应的 Python 扩展。

## 2. 运行一个可解释的变换

配套的 `fold_offset.mlir` 返回当前 program 的编号，但中间多了一次加零：

```mlir
module {
  tt.func public @row_id() -> i32 {
    %id = tt.get_program_id x : i32
    %zero = arith.constant 0 : i32
    %offset = arith.addi %id, %zero : i32
    tt.return %offset : i32
  }
}
```

运行 canonicalizer：

```bash
artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  blog/examples/triton/fold_offset.mlir --canonicalize
```

加零消去后，返回值直接使用 program 编号。打印时 SSA 名称可以改变，关键关系如下：

```mlir
module {
  tt.func public @row_id() -> i32 {
    %0 = tt.get_program_id x : i32
    tt.return %0 : i32
  }
}
```

已有输入文件同时写有 `CHECK` 注释。FileCheck 会按照注释检查函数与返回关系，并要求它们之间没有 `arith.addi`。在当前 Linux x64 组合中，FileCheck 随预编译 LLVM 一起提供：

```bash
set -o pipefail
artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  blog/examples/triton/fold_offset.mlir --canonicalize \
  | artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin/FileCheck \
      blog/examples/triton/fold_offset.mlir
```

成功时 FileCheck 退出码为 0。若改写漏掉加零，或者错误地删掉返回关系，对应检查就会失败。完整输入见[fold_offset.mlir](../../../../../examples/triton/fold_offset.mlir)。

文件中的约束捕获 program 编号的 SSA 名称，再检查返回值确实使用它：

```mlir
// CHECK-LABEL: tt.func public @row_id
// CHECK: %[[ID:[a-zA-Z0-9_]+]] = tt.get_program_id x
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[ID]] : i32
```

`CHECK-LABEL` 定位函数，变量 `ID` 连接定义与使用，`CHECK-NOT` 检查相邻匹配范围内没有加法。把 `--canonicalize` 去掉时，IR 仍可解析，但保留的加法会使 FileCheck 失败。这是对输出行为的检查。

## 3. 核对上游规则测试

上游 `test/Triton/combine.mlir` 包含 Triton Combine 的多个正反例。文件第一行给出了需要运行的命令，可以使用刚构建的工具执行：

```bash
set -o pipefail
artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  upstream/triton-3.8.0/test/Triton/combine.mlir \
  --canonicalize --triton-combine \
  | artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin/FileCheck \
      upstream/triton-3.8.0/test/Triton/combine.mlir
```

阶段 3 的第一次 Pattern 练习会从其中一个明确的改写条件出发。学习者修改独立开发 checkout 中的局部实现，重新构建，再检查应当改写和应当保留的输入。

`lit` 可以批量执行测试文件的 `RUN` 行；这里直接执行同样的工具链，先确认固定源码、二进制和检查工具能够协作。缩减失败输入、构造反例与批量测试随具体修改任务展开。

两项正例和缺失优化的反例也可以通过[检查脚本](../../../../../examples/triton/tooling/verify_tools.py)保存结果：

```bash
python3 blog/examples/triton/tooling/verify_tools.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt
```

### 重新构建后确认入口

检查输出时同时看二进制路径、输入文件和 Pass 参数。修改版位于 `artifacts/builds/triton-t2/bin/triton-opt`，就将该路径明确传给 T2 检查器。shell 中另一个同名工具、Python 环境中的扩展以及原基线工具都可能继续保留，实验记录会区分它们。

如果配置阶段找不到头文件，先核对 `CMakeCache.txt` 中的源码路径、`LLVM_DIR` 与后端选项；如果链接阶段内存不足，可以降低并行度。编译成功后的 IR 解析、Pass 验证和设备数值错误进入[调试指南](./debugging.md)的不同入口。

### 使用范围

这些检查在 CPU 上运行编译器，验证 IR 改写和文本约束。涉及设备数值、资源或性能的修改，还需使用修改后构建的编译器生成目标代码，并按任务运行相应的设备测试。
