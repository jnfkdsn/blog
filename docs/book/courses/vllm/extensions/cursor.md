---
description: 从两条分块打分请求推导批内末行，再追踪完成掩码怎样控制结果复制。
keywords: vLLM、PoolingCursor、分块预填充、完成掩码、异步输出
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import PoolCursor from './PoolCursor.vue'
</script>

# 池化的末行索引与请求完成条件

[重排实验](../../../../../examples/vllm/results/extensions/score.json)里，北京文档第一次得了 0.2492 分，第二次得了 0.9946 分。这两个值都是同一个分类头算出来的。第一次算到第 64 行，输入还剩 21 行。

## 末行由当前批次决定

把请求编号记成 A、B。按模板拼接问题和文档后，A 长 85，B 长 89。每轮最多处理 64 行。第一轮先处理 A 的 64 行，第二轮处理 A 的剩余 21 行和 B 的前 43 行，第三轮才处理 B 的剩余 46 行。

设一批里第 $i$ 条请求本轮计算 $n_i$ 行。把行数累加成一组边界 $s_0=0$，$s_{i+1}=s_i+n_i$。请求在这个批次占据区间 $[s_i,s_{i+1})$。因此 `LAST` 选择的行是 $s_{i+1}-1$。这正是[构造池化游标](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/pool/metadata.py#L127)时从下一条起点减一的原因。

第二轮的边界是 0、21、64。A 的末行是 20，对应原文位置 84。B 的末行是 63，只对应它的原文位置 42。若用 84 去访问当前批的隐藏状态会越界。若一律取整批最后一行，则 A 拿到了 B 的中途结果。

<PoolCursor />

## 完成由请求自己的进度决定

对本例的普通分块预填充，记进入本轮时已经处理 $p_i$ 行，整段输入长 $L_i$。交付条件是 $p_i+n_i=L_i$。第二轮 A 满足 $64+21=85$，B 只有 $0+43<89$。这项判断需要知道各条请求是谁。

[PoolingRunner](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/pool/pooling_runner.py#L107)先用 `idx_mapping_np` 从持久槽中取出提示长度和池化参数。第二轮实际查的是槽 3 和槽 2。它还会从隐藏张量里排除为了执行形状而填充的行。随后模型池化器可以为每段选择末行并一起计算。此时 B 得到了 0.3229，完成标记却为假。

[复制输出](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L280)时，若结果已经叠成张量而且全部完成，可以整体复制。否则逐条检查，未完成项在返回列表的对应位置放 `None`。因此第二轮主机得到的是 `[0.9946, None]`。B 在下一轮重新用自己的第 88 个位置打分，分数约为 $9.15\times10^{-6}$。没有人需要把 0.3229 加进去。

同一个问题也会出现在[嵌入记录](../../../../../examples/vllm/results/extensions/embed.json)的最后一条长输入。87 行分成 64 和 23。第一段可以产生 1024 维向量，形状、长度都像一个完整的答案。仅凭输出张量的形状无法知道它能否交付。
