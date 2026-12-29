---
description: 拆开一份实际调度决定，按请求号重建输入区间和块表，区分调度次序、执行行序与返回次序。
keywords: NewRequestData、CachedRequestData、scheduled_new_reqs、scheduled_cached_reqs、finished_req_ids、logits_indices
updated: 2026-12-29
pageClass: compact-tables
---

# SchedulerOutput 怎样描述新请求、增量和结束

第三轮即将执行。调度器把 A、B、C 的输入行数写成 `{A: 1, B: 9, C: 9}`。单看这张表，执行端既不知道 B 的九项从哪里开始，也不知道 C 的九项是什么。调度器要和一个**跨轮保存状态**的执行端配合。

## 首次发送已知序列，后续只发增量

[`SchedulerOutput`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/output.py#L260-L310) 把“这一轮算多少”与“执行端要更新什么”分开。对照[第三轮的决定](../../../../../examples/vllm/results/schedule/chunk.txt)，为便于阅读，表中把内部编号缩写成外部名字。所有区间都从零计数。

| 请求 | 发送方式 | 起点 | 行数 | 本轮消息中的页号 |
|---|---|---:|---:|---|
| A | 增量 | 18 | 1 | 无 |
| B | 增量 | 46 | 9 | 6 |
| C | 首次 | 0 | 9 | 7 |

C 随 [`NewRequestData`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/output.py#L45-L100) 进入执行端。已知输入、采样参数、完整块表和开始位置都随请求一起交付。这里 C 的九项刚好一次能算完。回看第一轮的 B，更容易看出两种长度的区别。发送的 `prefill_token_ids` 有 55 项，`num_scheduled_tokens` 只有 15。后面四十项已经交给执行端保存。

A、B 出现在 [`CachedRequestData`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/output.py#L156-L182) 里。这里的 cached 指执行端已有请求状态。B 第一轮的前缀命中为零，第二轮照样使用这个结构。源码按同一次循环向若干[平行列表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2218-L2257)追加请求号、进度和新增块号。先找 B 的下标，再取这个下标对应的各个字段。

## 从增量消息重建块表和输入编号

B 首轮收到块表 `[3]`。第二轮消息追加 `[4,5]`，第三轮追加 `[6]`。因此第三轮可用 `[3,4,5,6]`。若把第三轮消息当作完整表，就连位置 46 原来属于哪一页都无从查起。

再用起点 46 和行数 9，取原提示的区间 $[46,55)$。B 的提示从编号 500 连续递增，输入应当是 546 到 554。可以先用消息重建出这九个编号，再打开设备记录检验预测。在读者工程根目录运行下面这段程序。采集程序把上游的平行列表按请求号整理成 `delta`，便于在文件中选定一条请求。

```python
import json
from pathlib import Path

lines = Path("results/schedule/chunk.txt").read_text().splitlines()
events = [json.loads(line) for line in lines]
uid = next(e["uid"] for e in events if e["event"] == "add" and e["name"] == "B")
table = []
for d in events:
    if d["event"] != "decision" or d["t"] > 3:
        continue
    if uid in d["new"]:
        msg = d["new"][uid]
        prompt = msg["known"]
        table = msg["pages"].copy()
    else:
        msg = d["delta"][uid]
        table.extend(msg["pages"])
    start = msg["start"]
    end = start + d["counts"][uid]
    part = prompt[start:end]
    print(d["t"], table, start, end, part[0], part[-1])
```

第三行应为 `3 [3, 4, 5, 6] 46 55 546 554`。还不能直接用这段程序推到第四轮。那时 B 已经进入解码，新增的编号并不在原提示里。

这时调度器对象中的进度已经是 55。[消息先构造](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1869-L1889)，[对象随后更新](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2096-L2116)，才让执行端仍能读到 46。

A 需要的是上一轮生成的编号 16。增量包里的 `new_token_ids` 却是空列表。这个分支只在特定的流水线并行配置下附带编号。单卡运行器[把已采样的结果写回请求状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L620-L640)，可以在本地取用。这里的空列表只表示调度器没有重复发送编号。

## 调度顺序与设备取行顺序可以不同

[第 1 章解释 `req_indices`](../entry/step.md#更新进度时为什么还要带上原来的决定)时，曾假设 A、B 在执行端换了顺序。这里可以看到一次真实的换序。第一轮的调度决定先列 A 后列 B，`inputs.uids` 却先列 B 后列 A。按记录中的分界 `[0,15,32]` 切开，前 15 行属于 B，接下来的 17 行属于 A。两段的末行下标分别为 14 和 31。[按下标取得隐藏向量](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1818-L1821)后，采样路径做了两行词表投影。

为什么只有 A 返回？B 的位置 14 之后已有确定的提示内容。[采样器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/sample/sampler.py#L186-L201)会检查[每条序列是否到达预填充末尾](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L537-L564)。对 B，已覆盖的长度 15 小于 55，有效采样数被置为零。对 A，17 等于 17，可以把预测接到已知序列后面。于是第一轮有 32 行输入、两行采样投影、一个新词元。

## 完成通知与重新建立状态

C 在第三轮结果里完成。第四轮不再为它分配行，`finished_req_ids` 中却出现 C 的编号。这个集合通知执行端清理旧状态。上一轮的应用已经拿到完整回复，仍有后续的引擎工作。

还有一种值得留意的组合。调度器认识请求，执行端却已丢弃它原来的状态。第 9 章会看到一条带着既有输出重新进入 `scheduled_new_reqs` 的请求。判断一份消息应当追加还是重建，首先应看接收方还保留着什么。
