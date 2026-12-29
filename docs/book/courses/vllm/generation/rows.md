---
description: 从两条有约束、一条自由生成的请求，推导掩码行、模型输入行与预测行的索引关系。
keywords: vLLM、批内排序、词表掩码、cu_num_logits、Triton
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import MaskOrder from './MaskOrder.vue'
</script>

# 混批时，语法掩码怎样找到对应的 logits 行

如果按提交顺序写入掩码，下面这个批次中有两条请求会被错误地修改。

| 请求 | 提示长度 | 输出要求 |
|---|---:|---|
| word | 8 | `cat` 或 `car` |
| free | 2 | 自由生成 |
| number | 4 | `897` |

按此顺序同时提交。第一轮的[实际输入](../../../../../examples/vllm/results/generation/mixed.json)却先放 free 的两项，再放 number 的四项，最后才是 word。输出头取第 1、5、13 行，产生三行词表分数。以下编号都从零开始。

## 用请求身份连接两份不同的列表

[调度器收集语法请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2603-L2625)时，依次检查本轮安排的请求，还在处理提示中间块的请求不需要采样，没有语法的请求也不需要掩码。这里留下 `[word, number]`。第一行允许四个英文词元，第二行只允许编号 23，也就是数字 8。

执行端的三行分数却属于 `[free, number, word]`。若把两张矩阵从第零行对齐，free 只能在四个英文词元里选择，word 反倒可以生成任何东西。number 恰好没有出错，单独检查它根本发现不了问题。

<MaskOrder />

第二轮每条请求都只输入一项。执行顺序变为 `[word, free, number]`，掩码顺序仍为 `[word, number]`。一次正确的对应关系也不能沿用到下一批。[执行端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/structured_outputs.py#L20-L51)在当前批内按请求 ID 建立映射。此处的请求序号与[常驻状态槽](../runner/state.md)用途不同。状态槽能找到这条请求的采样参数，却不能说明这次投影把它排在第几行。

## 一条请求可以有多行预测

开启投机解码后，引擎可能一次验证两个预测出来的词元，通常称为**草稿**。它要在起点选第一项，假设第一项正确再选第二项，假设两项都正确还可以多选一项。一条请求因此可能贡献三行分数。实际行数随请求变化。

主机把每条语法请求的掩码按固定间距 $S$ 排列，本例最多两个草稿时 $S=3$。设语法列表中的第 $g$ 条请求在设备批内排第 $i$，局部预测位置为 $t$。记 $C$ 为 `cu_num_logits`，即设备上各条请求预测行数的前缀和。

| 所需的量 | 计算方法 |
|---|---|
| 主机上存放掩码的行号 | $gS+t$ |
| 送给内核的映射值 | $iS+t$ |
| 这条请求实际有多少行分数 | $C[i+1]-C[i]$ |
| 真正要修改的行号 | 仅当 $t < C[i+1]-C[i]$ 时取 $C[i]+t$ |

固定间距使主机不用先等设备返回每条请求的最终行数。代价是会有未使用的掩码槽。比如[同步验证第二轮](../../../../../examples/vllm/results/generation/sync.json)的 $C=[0,3,6,8]$。最后一条请求虽然保留了三个槽，却只产生两行预测。局部位置 2 必须跳过，不能读出多余一行的内容就解释成一个新约束。第 29 章还会看到[预算改变行数](./budget.md)的另一种原因。

## 一个编号怎样变成负无穷

词表宽度 151,936。每 32 个编号压成一个 32 位整数，一行占 4,748 个整数，即 18,992 字节。第一轮 word 允许编号 66。它在下标 2 的整数中，位偏移也是 2，因为 $66=2\times32+2$。位为 1 时保留模型分数，位为 0 时对应列被写成负无穷。只看编号 66 是否出现过，无法推断它最后会不会胜出。

[Triton 内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/structured_outputs.py#L57-L99)的两个网格轴分别选择掩码行和词表片段。每片覆盖 8,192 列，最后一片需要防止越界。写入还要满足刚才推导的局部位置条件。屏蔽操作直接改写分数，`unmasked` 必须在调用前保存。本机日志显示页锁定内存不可用，缓冲池走了显式复制路径，函数名中的 UVA 不能证明本次传输方式。

在 `examples/vllm` 下运行 `python3 generation/read.py 28 --detail`，先核对两轮的 `query` 与 `logits` 区间，再看 [`kept`](../../../../../examples/vllm/results/generation/mixed.json)。第一轮是 151936、1、4，第二轮是 3、151936、1。自由生成的整行一直保留，英文请求却从四个选项变成了三个。下一篇研究[后面这些掩码什么时候才能计算](./trial.md)。
