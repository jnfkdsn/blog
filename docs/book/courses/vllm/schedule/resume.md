---
description: 逐轮解释 Q 两次命中 128 项却只有一次成功，核对重发的完整请求、设备输入和前端 num_cached_tokens。
keywords: 重新准入、重算、recomputation、num_cached_tokens、prefill_stats、record_prefix_cache_stats
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Resume from './Resume.vue'
</script>

# 抢占后重新准入，进度为零为何只需执行一行

Q 回到了等待队列，计算进度为零。此时可以从它保留的 129 个词元重新建立全部历史。第 7 章还给出另一条路。以前计算的八张页可能仍有索引，只需重新取得引用。哪条路实际可走，要看下一次查找和分配。

## 第四轮的 128 项命中为什么不能使用

[上一轮释放的页](../../../../../examples/vllm/results/schedule/pressure.txt)按逻辑顺序为 `[9,10,11,12,14,15,16,17]`。Q 的已知长度为 129，故允许跳过 128 项。八个键都能查到。

但这些页恰好就是全部八张空闲页。取回八张，还要一张保存位置 128。按[容量条件](./admission.md)，$8+1>8$。第四轮的 `lookup.hit` 为 128，紧接着 Q 的 `allocate.given` 为 `null`。没有为 Q 增加一处引用，也没有把它送入本批。

P 在这轮执行最后一次前向，得到第四项输出，然后归还九页。时间次序很重要。调度时仍在使用的页，不能提前作为本批结束后的空闲容量来计算。

<Resume />

## 重新准入时为何发送 129 项却只算一行

这一次有 17 张空闲页。命中的八张重新取得引用，未填满的旧页 13 现在位于队首，分给 Q 作第九页。第五轮 `inputs.tables` 回读到的顺序为

```text
逻辑块      0   1   2   3   4   5   6   7   8
物理页      9  10  11  12  14  15  16  17  13
```

引擎先前已经让执行端移除 Q 的状态。现在[按新请求方式重发](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1768-L1788)，内部编号沿用原来的 Q。原提示长 128，`prefill_token_ids` 长 129，最后一项是已经交付过的 198。[请求对象](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L328-L338)在有既有输出时会提供延长后的序列。发送完整序列是为了重建请求状态。决定中另有两个量，起点 128，本轮行数 1。

设备实际读入编号 198，位置 128，写入槽号 $13\times16=208$。这次产生第二项 220，累计返回 `[198,220]`。如果恢复时只恢复原来的 128 项提示，模型又会预测第一项，续写就从错误的边界开始了。

## 两次查找、一次复用，为什么前端还报零

在 `pressure.txt` 里，Q 在第四、五轮的两次 `lookup` 都返回 128。前端的 `cached` 从头到尾却是 0。它们统计的是不同事件。

| 在哪里观察 | 本次可以得出什么 |
|---|---|
| `get_computed_blocks` | 第四轮和第五轮各发现一遍同一段历史。两次发现不能相加成 256 个已复用位置 |
| [准入后的统计调用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1723-L1727) | 只有通过申请才到这里。[记录函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L306-L315)还会区分是否发生过抢占。本实验关闭了日志统计，没有据此声称读到了服务计数器 |
| `RequestOutput.num_cached_tokens` | 初次预填充时 Q 没有命中。抢占后重新查找不改写这个对外值 |

最后一行可以沿代码核对。调度器[首次填写](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1418-L1427)预填充统计时要求尚未发生抢占，随后[取出这份统计](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2865-L2870)交给输出处理器。[前端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L281-L289)在取得相应统计时才更新该值。用这个数诊断初次预填充很自然，单看它却会错过恢复时跳过的全部 128 项。

## 恢复输入与重复执行要分开计数

[关闭自动前缀缓存的对照](../../../../../examples/vllm/results/schedule/cold.txt)中，Q 同样在第三轮被抢占，第五轮重新进入。没有可读页时，本次输入从位置 0 开始，共 129 行。其中 128 行已经在前两轮执行过，最后一行 198 则是第一次作为输入。

因此，两次恢复的输入量分别是 1 和 129 行，重复执行量分别是 0 和 128 行。两次都经历了抢占和等待。只数抢占次数看不到这项代价，只数重复行又解释不了为什么第一种情况下，Q 在第二轮交付第一项后，也要等到第五轮才能交付第二项。
