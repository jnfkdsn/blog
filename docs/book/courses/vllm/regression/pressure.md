---
description: 用四条长提示追踪 41 次页申请失败，改变整段准入条件，复算唯一一次抢占后的缓存命中与额外工作。
keywords: vLLM、准入控制、分块预填充、抢占、scheduler_reserve_full_isl
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import AdmissionWindows from './AdmissionWindows.vue'
</script>

# KV 容量不足时，等待准入和运行中抢占怎样区分

四条提示同时进入引擎，编号 0 到 3。轮到请求 3 时还剩 25 页。它本轮能分到 180 行，只需 12 页。调度器却让这条请求等了 41 轮。

先看工作量。每条提示有 704 项，要求生成 48 项，忽略 EOS。前 704 个位置就能给出第一项输出。要拿到最后一项，还要输入前 47 项，合计处理 751 行。每条请求最多需要 47 页，四条同时持有的上界是 188 页。这个上界能说明大页池足够，单凭它却推不出小页池一定发生抢占。请求可以错峰使用同一张页。

## 调度器检验的是哪一个长度

每批允许 192 行。[AG 的第 11 批](../../../../../examples/vllm/results/regression/pressure-ag-total.json)先给请求 0、1 各一行，给请求 2 剩下的十行。轮到请求 3，计划给它 180 行。它没有可复用的前缀，当前空闲 25 页。

[等待队列的分配调用](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1640-L1667)把 `scheduler_reserve_full_isl` 交给 [KV 管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L581-L618)。这里开启了完整输入检查。它先按已知的 704 个位置估算整段需要的空间，需 44 页。25 页不够。这个检查既没有把未生成的 48 项全部预留，也没有先把 44 页真正分完。准入测试通过后才会按本轮要执行的部分实际取页。

从批次 11 到 51，41 次失败都发生在请求 3 尚未计算任何位置的时候。三个已入场的请求没有谁被赶出去。直到请求 0 完成释放 47 页，可分配页从 18 增到 65。批次 52 给请求 3 安排 190 行，用 12 页，调度后剩 53 页。由两边的空闲数和对应页需求可以反推中间这一步。

<AdmissionWindows />

## 放宽准入，真的让请求更快了吗

保持 AG 和 160 页不变，[只关闭完整输入检查](../../../../../examples/vllm/results/regression/pressure-ag-total-partial.json)。第 11 批这次能分到 12 页。第 12 批再算 189 行，累计到 369，已占 24 页。剩余空闲变成零。第 13 批若再给它 189 行需覆盖 558 个位置，累计 35 页，还差 11 页。受影响的请求已经在运行队列中。此时才出现一次真正的[抢占](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2048-L2088)，释放 24 页，进度重置，请求回到等待队列。

如果这次必须全部从头计算，总工作量应从 \(4\times751=3004\) 行增至 3373 行。为什么只测到 3085？

重新入场时的提示分成 190、190、36 行，一共只送了 416 行。它从 704 项里复用了 288 项，也就是 18 张整页。抢占前的 369 行中有 81 行需要重算，恰好解释总量的变化。这里能沿调度量倒推有效复用，不能把重置的进度当成缓存命中量，也不能假定每张写满过的页都还留在原处。

在[第二次跟踪](../../../../../examples/vllm/results/regression/resumed.json)里，另在 [get_computed_blocks](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L317-L360) 返回时读取命中长度。第 14 批还能查到 368 项。到第 24、28、36、40、44 批，依次降为 352、336、320、304、288。第 52 批真正入场时，仍然命中 288。查到一张空闲缓存页不等于占有它。等待者反复查到前缀却没能拿到继续计算的页，已入场的其他请求仍可取走这些页。这样可以把 81 行拆成尾页的一行和等待期间失去的五张整页。

## 当预算改变时，第四条请求的首项何时变慢

下面是[不带调度钩子的计时](../../../../../examples/vllm/regression/measure.py)。每组热身三次，再各跑七轮。每轮都重新提交四条提示，表中为中位数，单位毫秒。「首项」只看请求 3，「排空」看整批。页池列包含一张保留页。

| 条件 | 页池 | 首项 | 排空 |
|---|---:|---:|---:|
| 固定 KV，[AE](../../../../../examples/vllm/results/regression/load-ae-fixed.json) | 292 | 464 | 1347 |
| 固定 KV，[AG](../../../../../examples/vllm/results/regression/load-ag-fixed.json) | 292 | 438 | 1296 |
| 固定 KV，[Guard](../../../../../examples/vllm/results/regression/load-guard-fixed.json) | 292 | 431 | 1206 |
| 固定总预算，[AE](../../../../../examples/vllm/results/regression/load-ae-total.json) | 224 | 426 | 1247 |
| 固定总预算，[AG](../../../../../examples/vllm/results/regression/load-ag-total.json) | 160 | 1107 | 1826 |
| 固定总预算，[Guard](../../../../../examples/vllm/results/regression/load-guard-total.json) | 160 | 1098 | 1817 |
| 固定总预算，AG [放宽准入](../../../../../examples/vllm/results/regression/load-ag-total-partial.json) | 160 | 1378 | 2242 |

先确认改动有没有机会生效。在 292 页的 AG 和 Guard 调度记录里，非空批次只出现 1、2、3、4、149、192 行。改为 160 页、保持正常准入，出现的是 1、2、3、12、135、192 行。两组都绕开了 33–42 和 65–85 行。因此，表中排空从 1296 变为 1206 ms，不能用「跳过分段重放」来解释。**启动了修改版 Worker，仍可能整轮都走原有分派。**

读表时先在 AG 内部比较。固定 KV 时请求 3 在第 11 批入场，固定总预算时要到第 52 批。换 Guard 仍然只能提供 160 页。放宽准入虽让第一次执行提前，却没能让请求在其他长提示释放之前完成预填充。它还引入了额外工作。表中以独立进程测得的数百毫秒差值也包含运行波动，不能全部摊到重算的 81 行上。

## 只在恢复批次触发一次改动

关闭完整输入检查后，恢复请求在第 54 批处理最后 36 行提示，另有两条请求各一行解码。这次 38 行恰好落入改变区间。保持准入条件一致，另开两个诊断进程。逐批确认调度记录相同，再看这一批送到 Runner 的描述符和真实重放。

[AG](../../../../../examples/vllm/results/regression/probe-ag.json) 补到 64 行、重放 29 次。[Guard](../../../../../examples/vllm/results/regression/pressure-guard-total-partial.json) 直接执行 38 行、零次重放。请求 1、2、3 分别取位置 750、746、703。它们分别用来预测第 48、第 44 和第 1 项。三行的[全词表比较结果](../../../../../examples/vllm/results/regression/probe-scores.json)显示，每个分数都相同。只有这一批改变分派，两边拿到的 48 项输出也逐请求相同。

上述观测会复制分数。另取[不带钩子的 Guard 计时](../../../../../examples/vllm/results/regression/load-guard-total-partial.json)，请求 3 的首项和排空中位数分别为 1428 和 2332 ms。AG 对应 1378 和 2242 ms。一次执行里上百批只改一批，两个进程的整轮差值不足以识别这次切换的开销。若要测它，需要固定恢复前的状态，把这一次调用单独配对。

再把比较范围扩大到表中所有条件，能固定的是提示、生成上限和贪心规则。正常准入时都执行 3004 行，AE 和 AG 却有两条请求给出了不同的编号。放宽准入又使请求 1 在第 11 项发生变化。要用这张表判断能否部署，还得查明[输出第一次在哪里分叉](./divergence.md)。
