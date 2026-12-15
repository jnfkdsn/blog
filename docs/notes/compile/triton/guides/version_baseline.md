---
order: 40
title: 源码与实验版本基线
---

# 源码与实验版本基线

一次实验会用到三份相关但独立的东西：供阅读的源码、执行单 Pass 的 `triton-opt`、从 Python 编译并启动 kernel 的 Triton 安装包。把它们的来源对应起来，才能解释“修改了哪段实现，观察到的是谁生成的结果”。

课程主线固定为 Triton **3.8.0**，源码 commit 为 `c01b6774b1865984607d89d89d3a10833de92037`。[固定源码](https://github.com/triton-lang/triton/tree/c01b6774b1865984607d89d89d3a10833de92037)中的路径与正文链接对应，后端分支使用各自明确的快照。

## 1. 三种入口怎样配合

```mermaid
flowchart LR
  S[固定 Triton 源码] -->|CMake 构建| O[triton-opt]
  O -->|读取 MLIR，执行指定 Pass| I[转换后的 IR]
  P[Python Triton 安装包] -->|JIT 与原生扩展| K[目标代码与 kernel]
  I -->|选择 TTGIR 入口继续编译| P
```

原生工具适合只研究一个 Pattern、分析或 lowering：输入文件确定，命令行明确指定 Pass，输出可以直接比较。Python 安装包还负责 AST、特化、后端 pipeline、工具链、缓存和运行时，适合观察完整 kernel。

若改动位于 TTGIR 布局 Pass，可以让修改后的工具生成 TTGIR，再让安装包从该层进入 LLVM lowering；[综合项目](../cases/project.md)使用这种方式。若改动位于 LLVM lowering，就要继续使用修改后的 lowering 实现，或者构建对应 Python 扩展。实验的交接点决定实际执行哪份代码。

## 2. 固定版本与实际路径

以下路径以工作区根目录为基准：

| 对象 | 版本或位置 | 用途 |
|---|---|---|
| 源码 | `upstream/triton-3.8.0/`，上述 commit | 阅读与建立隔离开发副本 |
| Python | `artifacts/venvs/inductor-gpu/bin/python`，3.12.4 | 本轮课程实验解释器 |
| Python Triton | 3.8.0 | 完整编译与启动 |
| PyTorch | 2.14.1+cu126 | 实验张量、参考计算与计时 |
| 原生工具 | `artifacts/builds/triton-3.8.0-opt/bin/triton-opt` | 单 Pass 与局部 C++ 任务 |
| 主机编译器 | Clang 14，Release | 编译 Triton 本身 |
| LLVM 依赖 | `5f07f818b51b786b0a87b4e514882600ecba112f` | Triton 所用 MLIR/LLVM 库与工具 |
| 设备 | RTX 4060 Laptop，sm_89 | 已执行的 NVIDIA 数值与性能实验 |

LLVM 依赖来自 `cmake/llvm-info.json`，工具打印的版本为 `23.0.0git`。构建主机上的 Clang 版本与 Triton 链接的 LLVM 版本各有职责：前者编译 C++ 源文件，后者提供编译器运行时所用的分析、变换与目标代码生成。

2026-12-02 再次核对九个关键 Python 文件，安装包与固定源码逐字一致；包括 JIT、autotuner、编译入口、AST、语言语义及 NVIDIA/AMD 后端入口。原生工具和 `libtriton.so` 的路径与 SHA-256 保存在[本次环境记录](../../../../../examples/triton/results/tooling/environment.json)。原始构建记录继续保存在[历史基线](../../../../../examples/triton/baseline.json)。

## 3. 核对自己的运行环境

从工作区根目录运行：

```bash
artifacts/venvs/inductor-gpu/bin/python \
  blog/examples/triton/tooling/inspect_environment.py
```

脚本读取实际导入的包与扩展、源码 commit、九份 Python 文件、工具哈希和 CMake 配置，保存到 `blog/examples/triton/runs/tooling/environment.json`。它不访问 GPU。结果中的关键字段是：

```text
source_commit       阅读和修改的源码
package / extension 当前 Python 进程实际加载的位置
native_tool         单 Pass 使用的二进制
native_config       该工具的构建选项
python_source_comparison  安装包与源码的文件对照
```

两份同版本二进制可以有不同的构建选项和修改，因此实验记录同时保留路径、版本和哈希。自己改完 C++ 后，先让检查器接收新 `triton-opt` 的路径；从 Python 运行时，再核对扩展来源。

## 4. 后端目标与设备证据

后端编译可在主机 CPU 上完成，设备负责执行生成的程序。课程分别记录这两层：

| 路径 | 已有证据 | 进一步验证需要 |
|---|---|---|
| sm_89 | 原生 Pass、LLVM/PTX/cubin、设备数值与部分性能 | 具体改动的正反例与重复测量 |
| Hopper / Blackwell | sm_90a、sm_100a 等离线产物与资源；warp 分工协议推演 | 匹配架构的设备执行 |
| AMD CDNA | gfx942/gfx950 原生变换、LLVM、AMDGCN与HSACO | 对应 AMD 设备 |
| Triton-Ascend | `2badfc89e70a9b7a5e88463a116c2feddce4b101` 的适配源码 | 匹配工具链、CANN与设备 |
| AscendNPU-IR | `37c6ebc33d1789500014e6a7b2b62164b3cb566b` 的目标源码和测试预期 | 构建、前后端联调与设备执行 |

现代 NVIDIA 例子中能在 sm_89 展开的部分单独做了设备检查；这些结果对应其 sm_89 路径。NPU 两个快照用于分析工程职责，部署兼容性仍需联调。

## 5. 结果保存与版本更新

正文中的选定代码和结果保存在 blog 同仓库的 `examples/triton/` 与 `examples/triton/results/`，便于本地跳转和网站阅读。重新运行默认写入 `examples/triton/runs/`；大型构建、下载和作者临时实验留在工作区 `artifacts/`。

更换版本时，先保留一份原版本结果，再选与改动有关的输入重新编译。依次比较规则是否仍存在、输入 IR 是否改变、目标指令和资源是否不同，最后再更新性能结论。固定源码链接承担历史规则的精确查阅，新的结果记录新的 commit。

构建步骤见[原生工具指南](./source_build.md)，排查错误见[调试指南](./debugging.md)，每类证据的范围见[验证记录](./validation.md)。旧 v3.2.0 导读和早期稿保留在工作区站点外归档，当前实验按上表选择入口。
