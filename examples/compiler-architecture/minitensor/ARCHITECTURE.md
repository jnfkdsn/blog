---
title: MiniTensor · 工程架构、版本复现与跨阶段回归
description: 沿相同输入追踪两条编译路径，辨认能组合的能力，重建早期工具并让自己的改动接上下一阶段。
outline: [2, 3]
---

# MiniTensor · 工程架构、版本复现与跨阶段回归

[下载完整工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [第一次编译](./README.md) · [独立工程](./practice/EVOLUTION.md)

拿到最新工程，可以立即运行第一阶段的例子。接下来有两种读法。如果想知道一项新功能该改哪里，先在下图找到会接收它的路径。如果想亲自经历从三个操作到一个张量编译器的过程，可以[取出某一阶段的源码](#重建前一阶段的工具)，从那里开始维护自己的版本。

## 同一张图可以从哪里分开

![三个入口共享静态图验证。左侧的通用 CPU 编译器也为动态宿主生成行内核，右侧的多目标编译器只接限定图，生成的乘法和后处理两段 PTX 另用于驻留实验。](./paths.svg)

手写程序从 [MLIR 文本](./inputs/pair.mlir)开始，Python 函数经[符号构图](./mt/ir.py)，受支持的导出模型经[导入器](./mt/export.py)。后两种来源还要保留实参绑定和结果容器信息。比如同样返回两个张量，构图函数可能用元组交付，另一位作者可能给两项分别取名。仅拿到计算图还不能重建原来的 Python 调用方式。

从 [`mt.compile`](./mt/__init__.py) 往下，先看实参 `target`。

- **`cpu`** 进入 [`mtc.py`](./mtc.py)。[`mt-opt`](./tools/mt-opt.cpp) 验证程序，输出机器可读的图。可以[逐项降低](./lib/Lower.cpp)，也可以让[调度器](./lib/Schedule.cpp)把几个操作合成一个区域。最终交付可独立装载的 `model.so`。手写图也能从这个驱动开始。
- **`cuda`、`split` 或 `auto`** 进入[多目标构建器](./targets/build.py)。它也先验证源图，再[识别区域和查询能力](./targets/partition.py)，为乘法和后处理[分别生成程序](./targets/lower.py)。这里的宿主读取一份执行决定，可能调用两段 CPU 代码，也可能发出设备工作。

因此 `target="auto"` 选中 CPU 有两种可能。把 `XW+b` 后接 ReLU，可能进入多目标宿主的 CPU 分支。把图换成 RMSNorm，区域匹配失败，会退到第一条通用 CPU 路径。前者有 `host` 和两个目标对象，后者有 `model.so`。查 [`decision.json` 的生成位置](./targets/build.py)和实际入口，光看“CPU”无法区分。`opt="auto"` 则在第一条路径内部选调度，当前接口不接受它与非 `cpu` 目标同时开启。

## 哪些能力可以组合

| 需要交付什么 | 可以走的路径 | 容易越过的边界 |
|---|---|---|
| 一份静态张量程序 | [通用 CPU](./TENSORS.md)支持当前 14 项操作，包括后加的 `mt.rsqrt` | 仍受静态形状、类型和资源约束。框架导入有单独的操作范围 |
| 融合、打包或按行计算 | [CPU 调度](./OPTIMIZATION.md)根据图上的使用和返回选择区域 | 额外交付一个中间值可能改变选择 |
| 不带 Python 的动态批量服务 | [部署包](./VERSIONS.md)用一行和四行内核接收 2 至 8 行 | 仅开放三列输入的线性层和行中心化。线性层只返回两列激活结果 |
| 跨 CPU 和设备执行 | [多目标程序](./TARGETS.md)接受乘法、列偏置、ReLU 组成的静态图，必须交付 Y，可另交付 C | 混合路径把乘积交给设备。显式指定设备时，超出能力会拒绝 |
| RMSNorm 与残差 MLP | [静态 CPU](./EVOLUTION.md)有逐项和按模式调度两种实现 | 没有相应的框架导入、动态部署或 GPU 实现 |
| 跨请求保留参数 | [驻留宿主](./RESIDENCY.md)复用多目标编译生成的乘法和后处理两段 PTX | 固定线性图 `M=8,K=3,N=5`，只返回 Y，单个 Python 提交线程，最多两条在途请求 |

举个能检验这张图的改动。把线性层的返回值从 `Y` 改成 `(Y,C)`，CPU 的融合分析必须保留乘积。多目标实现还要检查是否需要额外下载它。动态批量服务的清单却只承诺一个结果，原有计划没有第二个返回槽。就算两个内核都能产生乘积，调用者仍不可能从这份旧清单取回它。

## 同一份输入跨过两条边界

先按[构建说明](./README.md#构建编译器并生成第一份制品)生成当前 `runs/build/mt-opt`，保持同一套 LLVM/MLIR 20.1.8 工具在 `PATH` 中。在解压后的 `examples/compiler-architecture/minitensor` 里，用 [`regression.py`](./regression.py) 做两组比较。输出放入临时目录，退出后自动清理。无需 CUDA。

```sh
MT_DISABLE_CUDA=1 python3 regression.py --tool runs/build/mt-opt
```

**整图与分块。** 同一份 `X[M,3]`，分别执行线性层和行中心化。行数从 2 到 8，共 14 组。每组先用静态编译器生成整图程序，核对解释结果和输入保护，再把相同输入交给独立部署进程的直接入口和计划入口。对照[输出](./results/evolution/regression.txt)里的两行。

```text
linear 4 static = direct = plan four 2
center 4 static = direct = plan four 1
```

两次都选了四行版本。线性层调用乘法和后处理，中心化一次调用就写出两份结果。最后那个数记录每个部署入口的调用次数，不能用返回值的个数推断。若三行也进入四行入口，程序即使碰巧算对几个数，检查也会失败。

**独立调用与设备驻留。** 换成 `8 × 3 × 5` 的线性图。七对请求中，每对先给旧参数和新参数分别跑一次第六阶段的原生 CPU 路径。再让早到的请求保留旧参数，发布新参数，让迟到的请求先结束。最后逐项核对两次返回与各自的 CPU 结果。测试交替只换偏置或只换权重，要求旧的未共享副本在最后一次完成后可回收。

默认运行的 [`Replay`](./residency.py) 用真实字节和模拟句柄重放这 14 次调用，最后调用图解释器。若已具备[设备工具链](./TARGETS.md)和可见的 sm_80 或更新设备，可以在同一次回归里另跑 14 次实际设备调用。先取消终端里可能已有的 `MT_DISABLE_CUDA` 设置。

```sh
CUDA=/usr/local/cuda-12.4 python3 regression.py --tool runs/build/mt-opt --gpu
```

[设备记录](./results/evolution/regression-gpu.txt)中能看到相同的早晚请求，第二组使用驻留宿主实际提交 PTX。这个对照检验两条路线在相同输入上的行为。两组实验各有自己的适用范围，动态宿主没有通过这次测试获得 GPU 能力。

## 七个可以回到的源码版本

下面的链接固定在 Git 提交上。第二、四、六阶段取了下一阶段开始前的修订版。第七阶段记录首次交付，当前下载包还包括后续修订和本页的回归入口。每一版使用自己目录中的构建说明。

| 阶段与版本 | 这一版可以从哪里读起 |
|---|---|
| 1　[bbdce6d](https://github.com/jnfkdsn/blog/tree/bbdce6db4ef323453520f3ae221d00675bb6ebdc/examples/compiler-architecture/minitensor) | 三种操作。沿 `inputs/pair.mlir` 追到 `model.so`，先看返回次序 |
| 2　[6cc854f](https://github.com/jnfkdsn/blog/tree/6cc854f44c5ff54c58ebe8d075f7166c44411d08/examples/compiler-architecture/minitensor) | `mt/` 加入构图、导入与绑定，比较两种来源 |
| 3　[e712927](https://github.com/jnfkdsn/blog/tree/e712927f83aa0c862d949930e37562cbf6f370c7/examples/compiler-architecture/minitensor) | `tensors.py` 进入广播、归约和形状变换，核对解释和降低 |
| 4　[9d35eda](https://github.com/jnfkdsn/blog/tree/9d35edafe916f9b46f88ddfb8e14afa0a6a53d82/examples/compiler-architecture/minitensor) | 看 `lib/Schedule.cpp` 如何从使用关系选循环，和 `off` 比较 |
| 5　[3bd5a38](https://github.com/jnfkdsn/blog/tree/3bd5a389cccebafdc791b4d174671202bffaeed7/examples/compiler-architecture/minitensor) | `batch.py` 把行内核交给 `runtime/service.cpp`。**运行前取下述自测修复** |
| 6　[435845b](https://github.com/jnfkdsn/blog/tree/435845b0419ccecfa86b8460ee26183784275831/examples/compiler-architecture/minitensor) | `targets/` 增加另一条生成路线，开始检查传输与完成次序 |
| 7　[db230ba](https://github.com/jnfkdsn/blog/tree/db230ba2b950a6ce92529d674d49aee098352c17/examples/compiler-architecture/minitensor) | `evolution.py` 扩展语言，`residency.py` 另改设备参数的寿命 |

第五阶段最初的自测给带偏移的输入留少了两个元素。第六阶段已修复。下面的命令在取第五阶段时只替换 `runtime/history.h`，保留第五阶段的其他源码。第七阶段初版的特殊值检查可能漏过未写出的 NaN，维护自己的版本时应同时参考现行[原生对照](./reference/native.py)。

## 重建前一阶段的工具

只有下载包时也能从公开历史中另取一份源码。先在当前 `minitensor` 目录准备一个仓库，只需取一次。已经有完整 Git 历史时可以直接设置 `repo` 为本地 blog 仓库的绝对路径。

```sh
mkdir -p runs
repo="$PWD/runs/history"
git clone --filter=blob:none --no-checkout https://github.com/jnfkdsn/blog.git "$repo"
```

先用第六阶段。要换阶段，替换 `rev` 为表中的编号。每次选择一个尚不存在的目录，保留自己手上的改动。

```sh
rev=435845b
sub=examples/compiler-architecture/minitensor
old="$PWD/runs/mt-$rev"
(
  set -eu
  mkdir "$old"
  version=$(git -C "$repo" rev-parse --verify "$rev^{commit}")
  git -C "$repo" archive "$version:$sub" | tar -xf - -C "$old"
  if [ "$version" = 3bd5a389cccebafdc791b4d174671202bffaeed7 ]; then
    git -C "$repo" show "435845b0419ccecfa86b8460ee26183784275831:$sub/runtime/history.h" > "$old/runtime/history.h"
  fi
  cd "$old"
  cmake -S . -B runs/build -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir" \
    -DCMAKE_BUILD_TYPE=Release -DMT_PRACTICE=OFF
  cmake --build runs/build -j2
  python3 check.py --tool runs/build/mt-opt
)
```

在当前目录用当前驱动比较第六阶段与第七阶段。前面已经生成本版的 `runs/build/mt-opt`。

```sh
python3 compare_tools.py "$old/runs/build/mt-opt" runs/build/mt-opt
```

[结果](./results/evolution/old.txt)中，线性层和行中心化都能通过旧工具与新工具，新的倒平方根在旧工具读取方言时就被拒绝。这个对照要求两版已经有相同的调度接口。回到前三阶段时，使用相应版本的 `check.py`，不要把还没有调度命令的工具交给这份比较程序。

## 让自己的改动进入下一阶段

保留一份未改动的参考目录和一份自己的工作目录。先把最能检验自己改动的输入、输出约定和重放命令放进自己的回归集合。然后比较相邻两个参考版本，找出必须移植的接口变化。例如从第四阶段接入第五阶段，可以先看

```sh
git -C "$repo" diff --stat 9d35eda 3bd5a38 -- "$sub"
git -C "$repo" diff 9d35eda 3bd5a38 -- "$sub/lib" "$sub/runtime"
```

若自己改过权重布局，先确认行内核要求的是原权重还是已转置的权重，再决定沿用哪一种打包器。把同一张旧图交给自己的编译器和参考版，留存调度与数值结果。接入宿主后，再对这张图运行分块对照。这样一旦出现偏差，就有两次可以比较的交付。旧图已经错了，先查原来的优化。整图仍正确而分块路径出错，再查宿主、偏移和绑定。自己的表示不同，可以保留外部请求和观察方法，重写适配部分。

[选择一项尚未示范的改动](./practice/EVOLUTION.md)
