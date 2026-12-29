---
description: 沿 execute_model 的更新顺序追踪槽位释放、块表覆盖和追加，再由上轮采样解释调度消息为何可以省去词元。
keywords: SchedulerOutput、finish_requests、add_requests、update_requests、StagedWriteTensor、last_sampled_tokens
updated: 2026-12-29
pageClass: compact-tables
---

# 新请求、增量与抢占怎样更新设备状态

第 5 轮，模型运行器必须先结束 P 的驻留，才能把槽 3 给 Q。第 6 轮，Q 的调度消息里却连要算的词元都没有。把这两份消息交给一个每轮都从空表开始的模型运行器，后者显然无法运行。`SchedulerOutput` 的含义取决于接收端保存了什么。

## 请求结束与抢占触发的槽位回收

从 [execute_model 的开头](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1929-L1953)往下读。它先处理已经结束或被抢占的请求，释放附属状态，再加入本轮新登记的请求，更新延续请求，提交块表写入。把[第 3–6 轮](../../../../../examples/vllm/results/runner/pressure.txt)的 `decision` 和 `release` 事件并排放置，能看见两个不同的删除时刻。

| 轮次 | 进入模型运行器时 | 本轮通知删除 | 新登记 | 本轮计算前 |
|---|---|---|---|---|
| 3 | P 在 3，Q 在 2 | Q 被抢占 | 无 | P 在 3 |
| 4 | P 在 3 | 无 | 无 | P 在 3 |
| 5 | P 在 3 | P 已结束 | Q | Q 在 3 |
| 6 | Q 在 3 | 无 | 无 | Q 在 3 |

P 最后一项在第 4 轮生成。核心确认它结束后，模型运行器在下一份调度消息里看到删除通知。第 3 轮删除 Q 则是因为抢占，用户仍在等它继续生成。两件事在调度器里意义相反，对当前模型运行器却有相同的后果，原来的状态槽可以交还。

[删除逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1315-L1353)先让还需要查槽号的模型状态处理请求，再从双向映射删除，最后清理关联对象。若同批删除多条，代码按内部号排序，使多个张量并行进程以相同次序释放。这里仅用到了单卡。[空闲表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/states.py#L91-L134)末端先压回 2，后压回 3。Q 再次登记便取到 3。原槽号没有随请求返回。

## 覆盖整张映射与追加页号有何区别

第 5 轮的 Q 出现在 `scheduled_new_reqs`。这里的“新”是相对于模型运行器。它带着完整的已知词元、起点 128、采样配置，还有下面这串页号。

```text
逻辑块       0   1   2   3   4   5   6   7   8
物理页       9  10  11  12  14  15  16  17  13
本轮开始前   └──────────── 已有 128 项 ──────┘  待写
```

[新登记路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1360-L1423)先处理可能存在的同号旧状态，再调用 `add_request`，并以 `overwrite=True` 写块表。如果沿着槽 3 中 P 的旧表继续追加，Q 的逻辑块 0 就可能读到 P 的物理页 1。正确性依赖有效表从头建立，不能靠“空闲数组里的每个字节都为零”来保证。

第 6 轮走[延续路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1424-L1460)。主机收到起点 129，已有物理页 13 尚有空间，无须另加页号。若跨过页边界，新页才按 `overwrite=False` 接到表尾。[块表写入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/block_table.py#L138-L172)分别维护写入起点和有效块数。主机上的进度副本用于组织批次，真正构造设备位置还要读设备进度。采用异步调度或允许拒绝草稿时，不能把两者无条件视为相等。

## 调度器不重发词元时，设备怎样取得上轮采样结果

第 5 轮确认有效候选后，设备上的 [post_update](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L620-L658) 把 220 存到槽 3 的 `last_sampled_tokens`，也写进已知词元表的位置 129。总长度从 129 增到 130。另一路按这一轮实际处理的行数，把已计算长度从 128 增到 129。下次准备解码输入时，模型运行器直接取这个采样结果。此时消息中的 `sent_tokens=[]` 与设备输入 `[220]` 可以同时成立。

恢复那一轮也只算一行，却必须从重新登记的已知词元中取 198。判断来源的依据是逻辑位置还在不在本次预填充范围内。若把“一行”当成“读上次采样”，刚换过主人的槽 3 就有机会把 P 留下的值带进 Q。

## 分批提交写入解决了什么问题

一次接收几十条变长提示，为每条都发起小拷贝会把数据准备拆成许多操作。[StagedWriteTensor](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/buffer_utils.py#L218-L285) 先攒下目标行、起点和连续内容，再一起提交。长度这类小表与潜在的大词元表也有不同放置方式。支持统一虚拟寻址的环境可以让设备访问固定的主机缓冲区，节省冷数据占用的显存。

本次 WSL 启动报告不能使用固定主机内存。[回退路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/buffer_utils.py#L52-L88)会显式复制，原想借用主机内存的大表也可能[直接分配在 GPU](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/buffer_utils.py#L188-L202)。从 `.gpu` 这个属性名无法判断物理位置。读者工程会主动回读设备数据，适合检查内容，不适合据此比较传输耗时。
