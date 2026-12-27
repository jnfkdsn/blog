---
description: 复用已有主机元数据，检查候选函数的加载路径、任务表、合并边界和图模式回退。
keywords: FlashInfer、plan、FA2、页表、CUDA Graph
updated: 2026-12-27
pageClass: compact-tables
---

# 在 FlashInfer 的计划入口替换分段决策

在应用层把历史拆成六次调用，会遇到一个麻烦。各段单独做 softmax 后，必须恢复全局分母才能合并输出，还要把可见范围、写槽和工作区的生存期重新安排一遍。这里可以只改更小的一处。FlashInfer 的 FA2 分页前向已经会做这些事，它只缺一个新的段宽选择。

## 先确认安装包和实验副本分别执行哪段代码

[实验脚本](../../../../../examples/inference-kernels/capstone/edit_fa2.py)固定 `flashinfer-python==0.5.2`，从已加载的 `BatchPrefillWithPagedKVCacheWrapper.plan` 读取 Python 源码。它核对插入位置唯一，写出 `candidate_fa2.py` 和统一差异，再将这个函数装到一个派生类上。原来的类仍保留安装包的方法。两条路径继续调用同一套原生计划器和设备实现。

运行时可以从 `inspect.getfile(cls.plan)` 检查函数来自哪一个文件。[结果的 source 字段](../../../../../examples/inference-kernels/capstone/results/holdout.json)还记录了两个模块名、函数源码摘要和插入的完整差异。这个写法便于把教学实验与安装环境隔开。它依赖特定版本的局部变量和私有字段，升级时应重新读源码。

## 页号数组的容量不能代替请求长度

[原函数](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/flashinfer/prefill.py#L1686-L1741)在这条调用路径里已经把 `qo_indptr` 和 `paged_kv_indptr` 取到主机。前者相邻偏移之差给出各请求的查询行数，后者给出页数。选择器只处理前者全部为 1 的情况。取后者的差分得到 `pages`，再调用前文的规则。

```python
q = qo.tolist()
if q != list(range(len(q))):
    return -1
p = kv.tolist()
return choose([b - a for a, b in zip(p, p[1:])]) or -1
```

这里的 `-1` 保留原来的自动选择。若为最大批量提前分配 4096 个页号，当前真正使用的可能只有 338 个。即使用最后一个偏移读到了 338，也仍分不清六条都接近 56 页，还是一条独占 321 页。必须保留每一条边界。

插入点放在已有的主机取数之后，不额外为选择器从 GPU 取一次标量。读取主机数组、转换成列表、检查设备和分支也会花时间。调用者已指定正段宽、禁止切分、传入定制掩码或走图模式时，实验规则让出决定权。后端、形状、数据类型和工作区还有[明确的适用范围](../../../../../examples/inference-kernels/capstone/edit_fa2.py)。

## 从计划表读回真实任务

`middle` 得到的请求号依次是 `[0,0,0,0,0,0,1,2,3,4,5]`，段号为 `[0,1,2,3,4,5,0,0,0,0,0]`。每行每个查询头的合并边界为

```text
0    6    7    8    9    10    11
```

头一行取前六份，后五行各取一份。实际网格是 88 个主块和 96 个合并块。逻辑输出只需六行，计划器为局部状态预留的容量还要按查询块高度计算。在本版[工作区布局](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.2/include/flashinfer/attention/scheduler.cuh#L767-L778)下，按 11 项、块高 16、查询头 16、每头 128 个 FP32 槽再加一个统计槽的口径，共预留 $11\times16\times16=2816$ 份。每份占 516 字节，合计 1,453,056 字节。这是按计划推算的空间，具体输出元素怎样存放还要看内核。不能把它直接当成实测写流量。

## 图模式为什么仍然退回原策略

[容量对照](../../../../../examples/inference-kernels/capstone/holdout.py)用同一批输入建立图模式包装器。默认分配的主任务容量只有 6，实验规则退回，原调用能完成。随后显式要求 54 页，计划器要填 11 项，超出补齐容量，在执行之前就被拒绝。固定地址并不能让任务表自动长大。

计时程序还会把普通模式下已经准备好的调用录入一张固定图，反复执行。那张图的参数、工作区和任务表保持原样。它测的是同一计划反复消费的时间，不能用来证明下一批可以直接换入这张图。
