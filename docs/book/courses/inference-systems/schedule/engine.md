---
description: 把已到达请求交给可替换的调度策略，再从批次提案追到页池、模型调用、提交与流式交付。
keywords: 推理引擎、调度器、策略接口、连续批处理、整批校验、页表、Engine.turn
updated: 2026-12-17
pageClass: compact-tables
---

# 单机推理引擎的调度循环与策略接口

前四章从模型计算的角度看一次迭代。给定请求和输入段，能算出每一行的位置和用途。现在把这个过程放进一段持续运行的程序。程序接受新请求，执行一次前向，提交产生的结果，再根据**这次实际发生的变化**决定下一步做什么。只要还有请求未结束，批次就要一轮轮重新构造。

[读者工程](../../../labs/index.md#inference)有两种执行入口。`run.py schedule` 运行刚才的三请求推演。`serve.py` 接收按时到达的文本，调用本地 Qwen3 权重。两者共用 [Engine.turn](../../../../../examples/inference-systems/engine/iteration.py)。把这段代码读懂，就可以在小模型上修改决策，再把相同决策交给真实模型。

## 轮首快照里有哪些信息

引擎连续保留三种状态。请求对象保存提示、已提交的输出、交付上限和已经给过分的目标。页池保存哪些位置真正有 KV，以及这些页归谁。负载驱动器掌握还有哪些请求会在将来到达，什么时候通知取消，最终怎样停止。

调度器只收到从中提取出来的一份只读快照。五页实验第三轮开始时，按优先次序是

```text
请求    done    known    held
 A        4       5        2
 B        2       3        1
 C        1       2        1
```

另有空闲页数 1、行预算 4、页长 2、单条每轮上限 4。`done` 是已计算长度，`known` 包含刚产生的新项，`held` 是独占的页数。只有预留策略额外得到按公开生成上限算出的 `peak`。普通策略看不到下一次什么时候到达新请求，也拿不到小模型预存的答案。

## 先校验整批，再分配写入位置

默认的 [choose](../../../../../examples/inference-systems/engine/scheduler.py) 对这份快照返回

```python
victims = ["C"]
jobs = [("A", 1), ("B", 1)]
```

第一个列表要释放 C 的历史。第二个列表说明实际执行顺序及各自输入几行。此时还没有一张页改变主人。

引擎先算一遍释放后的余量，逐项检查成员是否重复、是否有人既被抢占又要入批、每人是否有足够的已知输入、整批是否超出行数和页数。若把 A 的行数改成 2，A 的第二项输入还没产生，提案会被拒绝。即使提案要求先撤销 C，也不应该真的丢掉它的页。

通过后，引擎清空 C 的页表，保留请求对象。从 A、B 的 `done` 开始截取编号，调用[行表程序](../../../../../examples/inference-systems/engine/rows.py)，在后端为本轮输入取得可写槽。这个教学实现只处理同步、独占的历史。若开放跨请求前缀共享，就要把前面讨论过的实际回收量和写时复制纳入校验，不能继续拿 `held` 相加。

## 设备执行、结果提交和交付是三个时刻

[GPU 入口](../../../../../examples/inference-systems/engine/device_engine.py)把每条请求截至本段末尾的编号传给 [append](../../../../../examples/inference-systems/engine/device_pages.py)。它用旧页表长度截掉已算前缀。真正进入嵌入层的只有新增行。每层将新 K、V 写到页池，再按请求边界执行分页注意力。全部层完成并同步后，才能发布新的可读长度。

正常生成只投影 `take` 指定的行。结果返回后，`Engine.turn` 先登记提示分数和各请求的新编号。最后，[驱动器](../../../../../examples/inference-systems/engine/driver.py)把编号交给输出端，依据实际停止或取消决定回收。于是请求有时拥有刚写好的 KV 但没有新输出，有时已经交付新 token 而它的 KV 还没算。这两种状态都正常。

这段程序遇到模型异常会终止本次运行。前面的提案校验能拒绝不合法的分配，并不提供整台服务崩溃后的事务恢复。

## 替换调度策略后怎样核对执行结果

试着改变谁先得到一行。进入解压后的 `examples/inference-systems`，在 Python 中运行

```python
from engine.scheduler import choose
from engine.teaching import simulate

def reverse(ready, free, budget, width, chunk, policy):
    return choose(ready[::-1], free, budget, width, chunk, policy)

trial = simulate(6, planner=reverse)
print(trial["rounds"][0]["rows"])
print(trial["summary"])
```

六页足够三人都增长到各自峰值。反序后首轮先处理 B 的两行，余下两行给 A。第一个拿到输出的人换了，A 的提示也被切开了。[独立检查器](../../../../../examples/inference-systems/checks/sync_pages.py)从请求表和记录重建每次输入的位置与编号，不要求新策略复制默认的页号和次序。若新策略会随时间改变优先级，还要检查它能否保证有人先完成。

在 `serve.py` 调用 `drive` 的地方也可传入 `planner=reverse`。先用[下面的两页实验](./recovery.md)看清默认执行轨迹。策略改变以后，哪些输入可以重新算，哪些结果必须原样保留，就有了核对依据。
