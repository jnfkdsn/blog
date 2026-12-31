---
description: 从同一接收批推导去重行、展开槽和对齐前缀，在两版接口中找到回送与等待的依据。
keywords: DeepEP、EPHandle、ElasticBuffer、EPBuffer、dispatch、combine
updated: 2026-12-31
pageClass: compact-tables ep-values
---

<script setup>
import ExpertOffsets from "./ExpertOffsets.vue"
</script>

# 读懂 DeepEP 的分发句柄和两种接收布局

[三进程程序](./dispatch.md)用一张表保存每个来源的接收区段，用另一张表把输入展开到本地专家。一次前向结束以前，至少还有两处需要这些信息。专家矩阵乘要知道自己的行在哪里，回送操作要知道怎样把这些行还给调用者。

在 DeepEP 中，`dispatch` 除了交付张量，还返回一个通信句柄 `EPHandle`。读这个接口，最容易误解的是多个字段都在描述“收到了多少 token”。接收的原始行数、专家的任务数、为专家预留的对齐槽数可以同时不同。

## 一批输入有三种长度

取之前秩 2 的四行。为方便对照句柄的组内前缀，先把三个参与者看成同一个高速互联组。来自各秩的去重行分别为 2、2、0，于是组内的含端点前缀和是 $[2,4,4]$。最后的 4 就是目的秩需要的输入行数。

从专家看，4 号收 A、B、C，5 号收 B、D。未对齐计数为 $[3,2]$，合计 5。若把每段起点对齐到 4 的倍数，第二段从 4 开始，最后一个有效任务下标为 5。两段都占满对齐空间时一共要留 8 个槽。

<ExpertOffsets />

[`EPHandle` 的字段说明](https://github.com/deepseek-ai/DeepEP/blob/a56d6156febcd9976e55adc85b5155bfac9f28f8/deep_ep/buffers/elastic.py#L27-L55)把两种视角分开了。`psum_num_recv_tokens_per_scaleup_rank` 描述来自同一高速互联范围内各秩的去重行。`psum_num_recv_tokens_per_expert` 让调用方找到本地专家的段，解释它之前要先确认 `do_expand`。

- **未展开。** 接收向量仍可由多个本地专家共享。按专家统计的对齐计数做含端点前缀和，本例为 $[4,8]$。最后的 8 不能拿来推断传了八行输入。
- **已展开。** 一个选择占一个专家槽。前缀元素指向本段最后一个有效槽的后一位，本例为 $[3,6]$。第二位的 6 包含前段对齐产生的空隙。用 $6-3$ 会多算一行，实际是 $6-\operatorname{align}(3,4)=2$。

一般地，设上一段有效结束位置为 $p_{i-1}$，首段之前取 0。令 $s_i$ 为将 $p_{i-1}$ 向上对齐后的值。当前专家有 $p_i-s_i$ 项。这个规则还能处理空专家，空段的结束位置等于其起点。一个进程上有多少个槽能读出有意义的数据，要看真实计数和掩码。[是否清零间隙](https://github.com/deepseek-ai/DeepEP/blob/a56d6156febcd9976e55adc85b5155bfac9f28f8/deep_ep/buffers/elastic.py#L910-L915)也是单独的控制项。

## 回送为什么要带原句柄

[`combine`](https://github.com/deepseek-ai/DeepEP/blob/a56d6156febcd9976e55adc85b5155bfac9f28f8/deep_ep/buffers/elastic.py#L1058-L1082) 接受结果和这次分发的句柄。源词元下标、缓冲槽、选择表和混合转发时的元数据能帮助它恢复对应关系。上层还要用自己的批记录找回请求实例，这些服务层身份并不都存在于通信库里。

前面让 B 的两个选择对调过。两种布局下，按来源和按专家的全部计数都可以相同。只保留两个前缀数组，不可能恢复每一项系数的归属。若利用[缓存句柄](https://github.com/deepseek-ai/DeepEP/blob/a56d6156febcd9976e55adc85b5155bfac9f28f8/deep_ep/buffers/elastic.py#L933-L965)跳过布局计算，就要保证这次输入和缓存的选择、次序及槽映射相容。两个批形状相同远远不够。

## 计数什么时候必须让主机知道

如果 CPU 要按精确长度分配下一块内存，它就必须在某个时刻等计数回来。提前按上限分配，设备可以携带有效长度继续工作，代价是更多保留空间，消费者也要能识别无效行。`do_cpu_sync` 影响取得精确计数的时机，`async_with_compute_stream` 影响当前流是否立即等待。这是两条不同的依赖。

上述 `ElasticBuffer` 对应 [vLLM 0.36.0 镜像指定的 DeepEP 版本](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/docker/Dockerfile#L542)。另一个[`EPBuffer` 快照](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L639-L665)的 `defer_epilogue` 可以把主机等计数和收尾复制推迟到调用 `event.current_stream_wait()` 的地方，要求异步模式。若下一行代码就调用等待，仍没有插入别的计算。只有找到不依赖结果的工作，推迟等待才可能缩短执行时间。

这里用接口解释数据结构，四行算例来自自己的 Gloo 程序。DeepEP 的内核、网卡流量和实际调用分支没有在这台单卡主机上跑过。
