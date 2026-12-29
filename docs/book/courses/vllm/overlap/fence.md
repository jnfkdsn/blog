---
description: 区分本地主流排序、连接器持有和按批次序号延迟还页，调用实际调度器检验释放条件。
keywords: vLLM、KV Connector、defer_block_free、延迟释放、并发写入
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Fence from './Fence.vue'
</script>

# KV 页何时可以再分配，何时要等待在途写入

设一张页先属于 A，再分给 B。A 最后一次写入这张页记为 $W_A$，B 第一次写入记为 $W_B$。如果两次写入的地址相同，而且要保留 B 的内容，必须保证 $W_A$ 先于 $W_B$。A 若还有读取这张页的操作，这些读取也要在 B 覆盖之前结束。

调度器把页号交给 B 只是一次主机操作。它能提前完成这次分配，条件是**下一位使用者真正接触页内容时，旧的访问已经排在前面或已完成**。

## 为什么本地批次在途也能归还页

[九页复用实验](./cancel.md)用单卡、同一运行器、没有外部 KV 传输。旧批对 KV 的读写和后继批的写入按本地计算流顺序执行。提交新命令时，无需先让 CPU 等到旧命令全部结束。复制流还在处理的采样输出有自己的存储。它取回的是编号和有效项数，后继请求覆盖 KV 页不会把旧编号改成新编号。

假设现在 B 的历史由另一台机器发来，连接器一拿到页号就能通过与主流无序的路径把数据写进去。即使核心严格先提交 A 再分配 B，以下交错仍有可能发生。

1. A 的写命令进入计算流，还在等前面的计算。
2. 调度器撤销 A，把页交给 B。外部传输先写完 B 的历史。
3. A 的旧命令随后才执行，覆盖了这张页。B 读取时，页号完全正确，内容却已经错了。

请求号检查能挡住 A 的迟到采样，挡不住这次写入。需要改变内存访问次序，或者延后页对其他使用者的可见时间。

## 哪一步的确认允许块池重新使用这张页

在本版[调度器初始化](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L188-L223)中，`defer_block_free` 默认关闭。创建 KV 连接器以后，还需要同时具备多批在途能力，以及接收 KV 或连接器声明存在无序加载的条件，才启用这项保护。在本章所有本地实测里它都是关闭的。

启用后，[非空决定](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2020-L2026)推进 `sched_step_seq`，并在[实际参与的请求上](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2106-L2116)写入 `last_sched_seq`。对应结果按顺序进入[更新函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2660-L2666)时，`processed_step_seq` 向前移动。这两个序号只计有输入行的工作。不能直接拿读者工程里包含零行的 `seq` 代替。

假设已安排到 8，处理到 6。请求最后参加的是第 7 批。删除请求时，调度器先判断 7 是否已经被处理。答案是否定的，它就把页从请求的块表中摘下，连同一个等待序号存入 `deferred_frees`，暂不交回块池。容易忽略的是，[记录的等待序号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3628-L3645)取当前已经安排到的 **8**。

<Fence />

这里有两个不同的问题。请求自己的最后一步用于判断是否需要等。进入待释放队列以后，这条路径保守地等到提出释放时已安排的那批也被处理。于是处理到 7 时，页虽然已不在请求表上，块池仍收不到它。到 8 才按逆序归还。[清理循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3658-L3672)从队首开始，见到未满足的序号便停下。其他来源的保留页若让等待序号略有错位，后面已经满足条件的页也可能多等一轮。

[边界程序](../../../../../examples/vllm/overlap/boundaries.py)直接调用发行版的判断、摘页与清理方法，把块池换成能记录调用的替身。[三组结果](../../../../../examples/vllm/results/overlap/boundaries.txt)分别对应保护关闭、最后一步已经处理、仍有在途步骤。它验证了调度器什么时候调用归还接口。上游的[多步延迟归还测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/core/test_deferred_block_free.py#L326-L375)再向前走了一步。它先连续安排 33、1、1 行再撤销请求，每次送回一份模拟结果，直接核对页池的可分配数量。前两次不能释放，第三次才应恢复到初值。真正的远端传输、流之间的同步和传输失败要在接入相应连接器后另测。

## 为什么处理到第八批就可以放行旧页

单调递增的序号本身不会阻止 GPU 写入。上面的算法还依赖一个执行端保证。把一批计入已处理进度前，**这批可能写回待释放页的工作必须已经完成**。沿[第 17 章的两条流](./device.md)可以找到普通生成中这条保证的来源。

本例里，主计算流先执行写入 KV 的前向，再采样。复制流在采样后等待主计算流此前的工作，完成复制才记录事件。核心取回结果时，[get_output](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L196-L218) 等过这个事件，才会进入调度器更新。于是普通前向里的 KV 写入已经排在这次确认之前。这里用到的只是事件覆盖的那一段工作，后续所有主计算流操作并不都在它的范围内。

草稿模型暴露了这个论证的边界。它可能在第一次记录复制事件**以后**又给同一步写 KV。若沿用第一次的事件，主机可以拿到采样结果，最后一次写入却仍在进行。[V2 运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2548-L2556)在有草稿模型且连接器要求步骤完成时，调用 `wait_for_stream`，让复制流重新等待主计算流，再记录一次事件。主机取回结果时等到的才是扩展后的范围。

执行端的[这项要求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/kv_connector.py#L152-L160)由必须交付 KV 或有无序加载触发。它规定“通知可以覆盖到哪次设备访问”。调度器的 `defer_block_free` 另由并发批次数和接收、加载条件决定，规定“归还页前是否需要等通知”。前者也可能为了发送而启用。两个开关的职责和条件各自独立。草稿和连接器的组合在这里依据固定版源码分析，单卡记录没有运行这条组合路径。

## 传输本身还没有结束时

有些请求还不能走到上面的摘页步骤。比如撤销一个正在等待远端 KV 的请求，如果加载确实已发起且没有完成，调度器在[结束请求时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3559-L3576)仍须保留资源。若只是排队等待发起，撤去这个计划后就不会再有完成通知，一味等通知反而无法回收。

另一个来源是[连接器在请求结束时要求继续持有块](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3583-L3618)。这种情况下，逻辑请求可以已经结束，调度器中的对象却还在，直到[传输完成通知](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L4182-L4211)允许继续释放。到了真正释放请求块时，仍要检查前面的批次序号保护。

因此，调查一张迟迟没回池的页，可以先找谁仍然持有引用，再查传输是否已经发出、是否结束，最后查已摘下的页在等待哪一步。仅看活跃请求数，既解释不了晚释放，也发现不了过早复用。
