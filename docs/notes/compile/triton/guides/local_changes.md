---
order: 30
title: 局部源码修改与正反例
---

# 局部源码修改与正反例

局部修改把教材中的判断变成可执行规则。三个任务分别练习地址改写合法性、访存宽度选择和归约通信范围。工程提供隔离源码、真实输入与检查器；你修改一项关键判断，重新构建，再解释前后产物为什么改变。

| 任务 | 输入信息 | 要实现的决定 | 观察结果 |
|---|---|---|---|
| T1 | 偏移类型、常量与溢出 | 两次addptr能否合并 | 合并偏移及返回关系 |
| T2 | 地址连续性、对齐、元素位宽 | 在已有安全上界内收窄向量宽度 | LLVM内嵌PTX的load/store宽度 |
| T3 | Linear Layout的lane基向量、归约轴 | 哪些lane位参与交换 | shuffle距离、shared与redux |

共用过程是：**运行原工具 → 建立新源码副本 → 修改并构建 → 指定新工具检查 → 解释正例和反例**。先保存基线，就能区分原程序行为与自己造成的变化。源码副本和构建目录成对使用，原上游checkout保持干净。

## 1. T1：恢复指针偏移合并判断

目标源码是 [Combine.cpp 的 isAddPtrOffsetCombinable](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/Combine.cpp#L23)。任务保留常量提取与整个 Pattern，只将最后的合法性判断替换为 `return false`。你需要处理同类型、64 位偏移，以及窄整数常量相加是否溢出。完整的地址与位宽推理见[基础改写](../frontend/canonicalization.md)。

从工作区根目录运行下列命令，生成独立副本：

```bash
python blog/examples/triton/course/prepare_source.py \
  --source upstream/triton-3.8.0 \
  --destination artifacts/exercises/triton-t1
```

脚本要求源 commit 匹配且 checkout 干净，目标目录尚不存在。它不会改基线源码，也不会覆盖已有练习。编辑副本的 `lib/Dialect/Triton/Transforms/Combine.cpp`，按[构建指南](./source_build.md)将 `-S` 换成这个副本、`-B` 换成 `artifacts/builds/triton-t1`，构建新 `triton-opt`。

检查命令为：

```bash
python blog/examples/triton/course/validate_course.py --ir \
  --triton-opt artifacts/builds/triton-t1/bin/triton-opt \
  --output blog/examples/triton/runs/t1
```

[输入](../../../../../examples/triton/course/offset_cases.mlir)含 10+15、-10+3、i32 最大值+1 和不同类型四种情况。前两种应合成一条 addptr，后两种应保留两条。脚本打印前后 IR 并检查每个函数；已有原生基线已通过这些检查。

在未完成的骨架中，前两种也会被拒绝，因此检查器会失败。完成判断后，确认合并偏移分别是25和-7，并且返回值继续使用正确地址。这个检查器还运行两组masked load/select用例，作为邻近规则的回归检查；工具路径、哈希和命令写入 `provenance.json`。

进一步加入动态 i32 和动态 i64 两例，解释它们为什么走不同判断。不要通过强制转换类型来绕过反例；应保持原程序的地址语义。

## 2. T2：修改真实访存宽度规则 {#t2-native}

目标是修改 [LoadStoreConversionBase::getVectorSize](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp)，将普通全局 load/store 的宽度上限从128位收窄到64位，保留已有的地址连续性、对齐与 mask 约束。这个任务观察安全收窄如何改变生成指令；性能取舍留给有设备测量的项目。

从工作区根目录准备独立副本：

```bash
python blog/examples/triton/load_store/prepare_t2.py \
  --source upstream/triton-3.8.0 \
  --destination artifacts/exercises/triton-t2
```

脚本在副本的 `third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp` 中留下一个 TODO；其余规则保持。完成这个判断后，按[构建指南](./source_build.md)使用新的 source/build 路径生成 `artifacts/builds/triton-t2/bin/triton-opt`。

```bash
python blog/examples/triton/load_store/check_t2.py \
  --triton-opt artifacts/builds/triton-t2/bin/triton-opt
```

检查器把[访存章节](../codegen/load_store.md)的五份真实 TTGIR 交给指定二进制，打印并核对 LLVM dialect 内嵌 PTX：宽访问收窄、mask2保持两元素组、mask1/address1仍为标量，FP16按32位字打包。load和store共用该函数，两者都要检查。输出保存在 `blog/examples/triton/runs/t2/`。

先运行原版工具并添加 `--expect baseline`，确认修改前的结果。完成修改后说明哪两处约束继续防止不安全访问，以及store为什么也改变。这里检验的是新C++生成的真实lowering产物；设备正确性与性能需要让后续工具链继续消费这些产物，或构建相应Python扩展。

宽FP32例应由一条 `v4.b32` 变成两条 `v2.b32`；mask只允许单元素时仍应是标量。FP16例按32位字打包，所以PTX的向量字数还要结合元素位宽解释，不能直接当作FP16元素数。

原来的 [analysis_rules.py](../../../../../examples/triton/course/exercises/analysis_rules.py) 连续性模型保留为可选推演，现有学习者实现保持。T2的主要验收改为真实C++与原生IR，不要求先完成该模型。

## 3. T3：归约的 lane 交换 {#t3-native}

任务在真实 [ReduceOpToLLVM.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp)的 `reduceWithinWarps` 中选择参与归约的 lane 位。骨架暂时让所有 lane 位参与，你需要根据 Linear Layout 的基向量和 `op.getAxis()` 恢复条件，保持不同输出之间的独立性。原理和七组输入见[并行归约](../scheduling/reduction.md)。

从工作区根目录准备隔离源码：

```bash
python blog/examples/triton/reduction/prepare_t3.py \
  --source upstream/triton-3.8.0 \
  --destination artifacts/exercises/triton-t3
```

编辑副本的 `lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp`，按[构建指南](./source_build.md)使用这份 source 和独立的 `artifacts/builds/triton-t3`，构建 `triton-opt`。然后运行：

```bash
python blog/examples/triton/reduction/check_t3.py \
  --triton-opt artifacts/builds/triton-t3/bin/triton-opt
```

检查器直接把七份真实 TTGIR 交给指定工具：整warp归约、八lane分组、沿另一轴归约、线程内四元素、整数专用指令、分组整数归约，以及非连续lane位。它从LLVM dialect中读取shuffle距离、shared需求和redux数量。原工具可用于先核对基线；修改后应继续保留非归约维度的独立结果。

原来的 `reduction_distances(lanes)` 教学模型保留为可选推演，已有学习者实现保持。主要验收改为原生C++ lowering；设备数值验证需要继续编译这些修改版产物，或构建相应Python扩展。

## 4. 从练习到真实优化

三个任务的观察范围逐步增加：T1 修改真实 Pattern 条件，T2 修改真实访存 lowering 的宽度选择；T3 修改真实归约 lowering 的 lane 选择条件。提交 review 时提供修改点、应成功和应拒绝的输入、实际使用的编译器路径，以及产物变化。设备相关改动补数值与资源检查，性能结论另附稳定测量。

T2/T3作者参考分别在独立源码中构建，并由各自的新二进制通过五组、七组lowering检查。这里的设备边界停在LLVM dialect；现有章节中的GPU结果来自固定安装包。后续测试修改版设备行为时，需要继续消费修改版产物或加载修改版扩展。

这些任务的公开骨架保持关键判断待填，已有学习者文件不作覆盖。提交review时附上你的源码差异与对应工具报告，完成状态根据这份实现单独记录。三项任务之后，[布局综合项目](../cases/project.md)提供把原生Pass产物接到GPU正确性与性能评估的完整入口。
