---
title: 通用 Pass 与目标后端如何共同组织编译
description: 从 Triton 和 AscendNPU IR 的管线入口追踪设备规格、布局决策和代码交付的职责。
keywords: PassManager、TritonGPU、Coalesce、布局转换消除、Gluon、AscendNPU IR、HIVM
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

# 通用 Pass 与目标后端如何共同组织编译

知道最后留下一次布局转换，仍然说不清它是哪一步决定的。打开 [Triton 3.8.0 的 NVIDIA 后端](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py)，从 `add_stages` 往里读。先固定上一节的 Python 内核、目标 `sm_89`、四个 warp 和一个流水级。若只在文件里搜 `coalesce`，很容易把不同入口和不同种类的搬运混在一起。

## 谁能决定哪些线程一起读

普通 Triton 入口登记 `ttir`、`ttgir`、`llir`、`ptx` 和 `cubin`。在 `make_ttir` 里，通用的内联、规范化和公共子表达式消除，与专用的 `combine`、广播重排穿插执行。`arith.addi` 和 `tt.load` 能出现在同一个块里，通用改写器可以给二者维护相同的使用链。可否合并两次读取，还需要访存效果等依据。查看 [Triton 的操作定义](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Dialect/Triton/IR/TritonOps.td)时，可以带着第 66 章开头删除条件区域的例子去读 `TT_LoadOp`。

`make_ttgir` 先传入目标、warp 数和每个 warp 的线程数等参数，将程序转换到带分布的表示。随后运行 [Coalesce](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp)。它会查 [AxisInfo](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp) 的分析结果。以转置读为例，读取地址相邻发生在 $i$ 变化时，写出地址相邻却发生在 $j$ 变化时。若要同一线程一次读取连续的若干项，应该沿哪个轴取？能取多宽，还受起始地址对齐、掩码是否一起变化等因素限制。

局部选择可以让相邻操作对布局提出冲突的要求。管线在多处运行 [RemoveLayoutConversions](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp)，尽力传播布局、重新安排计算，使不必要的转换消失。可以把这个过程想成给一个 SSA 值的定义和所有使用点同时选分布。只按一个加载的偏好设置类型，接下来就得处理用它做存储的一端。

## 在管线的哪一点观察

把写入位置固定，在[顺序读](../../../../../examples/mlir/research/results/row.ttgir)与[转置读](../../../../../examples/mlir/research/results/normal.ttgir)之间改变读取下标。两次编译的 TTGIR 都经历了布局分配。在前者，读写最后共用一套按列连续的分布。在后者，读写保留两套分布。若把观察点前移到清理之前，连顺序读都有转换要处理。

重放 [`make_ttgir` 的前几步](../../../../../examples/triton/pipelines/observe.py)，在初始转换、Coalesce、首次布局清理前、首次清理后各数一次 `ttg.convert_layout`。顺序读依次有 6、12、12、0 处，转置读有 6、12、12、1 处。某一步加入的转换可能随后消失，也可能迫使别处的类型一起改变。初始的六处与最后的一处无法按数量一一对应。

想复查这四个观察点，可按[手册](../../../../../examples/mlir/research/README.md)先跑 `tiles.py`。分段脚本来自另一个工程，需要单独下载，默认输入是转置读。

继续读 `make_llir`，还有目标相关的降级和 LLVM 优化。最终 PTX 交给汇编器得到设备可执行的 cubin。`kernel.metadata.shared` 把启动所需的共享内存量告诉运行时。实际调用还需要加载设备函数、提交网格并传递参数。第 56 章用过的宿主程序和这里的 Triton 运行时都要做这类工作，入口和工具链各有分工。

## Triton 与 AscendNPU IR 怎样引入设备规格

可以把刚才获得的解释缩成一个可查的问题。**目标规格第一次以什么形式出现，哪个变换真正使用它？**

同一个后端中，Gluon 入口已经走到 `gluon_to_ttgir`，不能照抄上面的普通入口。再看 [AscendNPU IR 的 PassPipeline.cpp](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Tools/bishengir-compile/PassPipeline.cpp)。`buildBiShengHIRPipeline` 会添加设备规格 Pass，传进目标和自定义核数等信息。随后按配置接入 HFusion、向 HIVM 的转换和 HIVM 优化。相邻的 `setupHIVMPipelineOptions` 还给出一条很具体的限制。在这个版本里，若目标不满足 `isAscend950`，会关闭这里的 `enableLayoutOptimization`。取到一个目标名和用它改变优化选项，分别有源码可查。反过来，满足这个条件也不能单凭这行代码断言某个算子已经改变布局。

这段对照只读了 NPU 端的管线构造，实调记录来自 NVIDIA 路径。两者共用的是组织变换、遍历操作和传递分析信息的能力。对设备的哪些限制值得进入类型、哪些只作为管线选项、何时接受一次昂贵的转换，仍需由具体编译器回答。下一节再做一次转置。只把输入视图向后挪一个元素，沿编译器和运行时追踪一个更具体的约束。原来的一次四项加载，还能照用吗？
