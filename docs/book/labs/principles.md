---
description: 从判断跟踪图的适用范围到扩展 FX 编译器。按兴趣选择一项实践，查看输入、约束和检验方法。
pageClass: compact-tables
outline: [2, 2]
---

# AI 编译通用原理 · 独立实践

[按能力选题](../courses/compilation-principles/index.md#practice) · [下载实验包](./index.md#principles)

只想做一次推导，可以从[一张图](#trace)或[两个只读窗口](#windows)开始。准备写程序，可以试着[扩展编译器](#peak)或[交付两批筛选结果](#batches)。各题可以分别完成。

需要代码时，解压实验包，在 `principles/examples/compilation-principles/` 下找到各题标出的目录。在自己的副本中工作。包内的单元测试检查课上的程序。要判断自己的设计是否成立，还需要能区分不同实现的输入、推导或运行记录。

## 第 3 章　只给一张图和一次运行 {#trace}

[图的出口与宿主程序](../courses/compilation-principles/resume.md) · [第一组手册](../../../examples/compilation-principles/graphs/README.md)

<!--@include: ../../../examples/compilation-principles/graphs/README.md#trace-->

## 第 7 章　转置之后还可以删掉偏置吗 {#transpose}

[从等式到检查程序](../courses/compilation-principles/prove-shift.md) · [第二组手册](../../../examples/compilation-principles/tensors/README.md)

<!--@include: ../../../examples/compilation-principles/tensors/README.md#transpose-->

## 第 9 章　为带旁路的计算图安排调用 {#branch}

[子图的调用次序](../courses/compilation-principles/contraction.md) · [第三组手册](../../../examples/compilation-principles/transform/README.md)

<!--@include: ../../../examples/compilation-principles/transform/README.md#branch-->

## 第 12 章　为分段提供的分数交付两种结果 {#segments}

[按组重算的代价](../courses/compilation-principles/grouped-recompute.md) · [第四组手册](../../../examples/compilation-principles/schedules/README.md)

<!--@include: ../../../examples/compilation-principles/schedules/README.md#segments-->

## 第 15 章　两个只读窗口归还之后 {#windows}

[任务之间的先后关系](../courses/compilation-principles/task-order.md) · [第五组手册](../../../examples/compilation-principles/storage/README.md)

<!--@include: ../../../examples/compilation-principles/storage/README.md#windows-->

## 第 17 章　两个窗口服务共用一份暂存区 {#scratch}

[拼接结果何时值得物化](../courses/compilation-principles/materialize.md) · [第六组手册](../../../examples/compilation-principles/versions/README.md)

<!--@include: ../../../examples/compilation-principles/versions/README.md#scratch-->

## 第 17 章选做　让编译器交付行最大值 {#peak}

[同一行计算在五章里的变化](../courses/compilation-principles/materialize.md#compile-peak) · [第六组手册](../../../examples/compilation-principles/versions/README.md)

程序从 [`peak` 的返回值](../../../examples/compilation-principles/transform/fx_shift.py)开始。先找到[识别器](../../../examples/compilation-principles/versions/compile_fx.py)停下的位置，再读[候选选择与循环生成](../../../examples/compilation-principles/versions/plans.py)及[调用与缓存](../../../examples/compilation-principles/versions/native.py)。如果只看生成的源码，怎样知道刚刚的请求实际调用了哪个函数？

<!--@include: ../../../examples/compilation-principles/versions/README.md#peak-->

## 第 19 章　有限容量下的多批筛选 {#batches}

[题面、三格示例与完成标准](../courses/compilation-principles/delivery-project.md) · [第八组手册](../../../examples/compilation-principles/selection/README.md)

进入 `selection/`，把[空白入口](../../../examples/compilation-principles/selection/submission.py)复制成 `mine.py`。用 Python 3.10 及以上版本。先看[调用者](../../../examples/compilation-principles/selection/caller.py)会发出哪些请求，完成自己的 `Session` 后再运行第二条命令。

```sh
python3 caller.py --preview
python3 caller.py --module mine
```

沿用 [`Ticket` 和 `Short`](../../../examples/compilation-principles/selection/interface.py)。$C$ 是总槽数，$F$ 是本次筛选前的空槽数，$m$ 是本批应保留的记录数。调用方只会把有效凭据原样传回。

<!--@include: ../../../examples/compilation-principles/selection/README.md#queries-->

第二条命令运行示例，再用种子 17 生成请求。测试会在每次查询后检查记录槽。只有 `select` 与 `release` 可以搬动记录。调用者自己保存的预期答案不属于实现可用的存储。

<!--@include: ../../../examples/compilation-principles/selection/README.md#heldout-->

[回到课程目录](../courses/compilation-principles/index.md#practice) · [回到实验中心](./index.md#principles)
