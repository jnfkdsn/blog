---
description: 沿恢复子模块、校验源文件和重新捕获的顺序，区分跨进程产物和进程内设备状态。
keywords: vLLM、AOT、重启、CUDA Graph
updated: 2026-12-29
pageClass: compact-tables
---

# 重启装载 AOT 产物后，为什么还要捕获 264 次

关闭创建缓存的 Python 进程，原配置再启动一次。第二次没有收到新的 Dynamo 图，第一次提示仍然重放了 29 次。如果把捕获、编译和重放都理解为“把模型变成一张图”，这份记录就没法解释。

| 启动时的累计计数 | [首次构建](../../../../../examples/vllm/results/compile/cold.json) | [新进程装载](../../../../../examples/vllm/results/compile/warm.json) |
| --- | ---: | ---: |
| 后端新见到的主干图 | 1 | 0 |
| Inductor 编译入口 | 29 | 0 |
| 保存 / 装载的子产物 | 3 / 0 | 0 / 3 |
| 保存 / 装载的 AOT 入口 | 1 / 0 | 0 / 1 |
| 捕获的 CUDA Graph | 264 | 264 |

## 恢复的是可调用的程序

看[合并产物的恢复过程](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/caching.py#L445-L579)。它先装载去重后的各份实现，再将子模块名、形状范围映射到这些可调用对象。父图中应当存在相应的子模块，符号尺寸参数的位置、返回值是否为元组也要能恢复。否则，程序即使能执行，调用者也可能在错误的位置传递尺寸或拆错返回值。

与[冷编译](./cut.md)对照，两个入口都要接回 `PiecewiseBackend` 和相应的设备图包装器。冷编译交给前者一份子图，等待生成程序。这里可以直接交给它按范围组织好的 `compiled_runnables`。再看 [finalize_loading](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/caching.py#L397-L424)，合并产物已经重建时，这一步可以直接返回。其他保存方式可能还需用恢复出的图和示例输入创建后端。

## 设备工作要绑定到这一次进程

程序知道应当对输入、权重和工作缓冲做哪些计算。具体的 GPU 地址却属于本进程。即使还是同一块卡，重新装载的权重、页池和运行器分配的输入也没有理由在上次地址继续有效。

这次运行先在新进程准备这些对象，再为 29 个普通区间各捕获九种提示规格，最后加上三种整段解码规格。服务时[第一次提示](../../../../../examples/vllm/results/compile/warm.json)只选择其中的 64 行规格。用完一批后再接一行，整段重放一次。比较两个进程的[词表分数和前缀页](../../../../../examples/vllm/results/compile/numerics.json)，本例中相同输入的记录一致。

两次创建引擎分别用时 22.73 秒和 9.41 秒。计时区间覆盖引擎构造，首次还包含诊断写盘，系统文件缓存和设备状态也未隔离。只测过这一对启动，不能把差额全部记给编译器。上表已经能直接回答哪些工作被复用。

## 让文件仍在，却不能继续用

[小实验](../../../../../examples/vllm/compile/boundaries.py)给 `_verify_source_unchanged` 一个临时模块，先保存 `return x + 1` 的来源记录。用相同内容校验通过。保持模块名、位置与函数名，改成 `return x + 2`，再查一次就得到[源码变化的异常](../../../../../examples/vllm/results/compile/boundaries.json)。这一步只调用真实的校验函数，未改动已安装的模型。

在通常的[装载路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L304-L344)中，校验失败会进入加载异常处理，允许重新构建。若用 `VLLM_FORCE_AOT_LOAD` 要求必须装入，异常会继续向外传。这样的实验与把 CUDA Graph 规格从 64 行改成 32 行不同。前者说明手里的程序可能已经过期，后者还要分别看配置是否触发新构建，以及新构建能否为某一次请求选择重放。

[下一章只看服务中的批次](./desc.md)。即使什么都不重建，前后两次调用仍可能走不同的图。
