---
description: 从一次真实的 19 行混批推导 query_start_loc、positions、seq_lens 和逐行词元来源，区分输入片段与完整可见历史。
keywords: 变长输入、ragged batch、query_start_loc、positions、seq_lens、idx_mapping
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Rows from './Rows.vue'
</script>

# 变长批次怎样把一维输入还原为多条序列

张量的第一维是 19。它可以表示一条长为 19 的提示，也可以表示 19 个用户各自的下一步。在 vLLM 的大部分模型层里，两者确实能用同样大小的矩阵乘法。只有当某个操作需要知道“前面还有谁”时，这种形状才显得信息不足。

先看[真实的第三批](../../../../../examples/vllm/results/runner/chunk.txt)。A 追加一个刚生成的词元。B 处理最后九个提示词元，C 从头处理九个。模型收到的输入编号依次是 16、546 到 554、700 到 708。编号本身没有分隔符，甚至可以重复。

## 用前缀和划分输入，用已有进度恢复位置

设请求已经按执行次序排好。用 $q_i$ 表示请求 $i$ 本次输入行数。把长度累加，得到每段的起点与最后一段的终点。

$$
s_0=0,\qquad s_{i+1}=s_i+q_i.
$$

这里 $q=[1,9,9]$，所以 `query_start_loc` 为 $[0,1,10,19]$。若知道请求序号 $i$，区间 $[s_i,s_{i+1})$ 内所有行都属于它。若手里只有一行 $r$，就在起点表中找最后一个不大于 $r$ 的起点。因为各段长度都为正，起点严格递增。找到所属段后，再用行号减去起点，就能唯一恢复请求序号和段内偏移。末尾的 19 只表示终点。

<Rows />

位置编码需要当前词元在自己序列中的位置。记 $p_i$ 为从状态槽读到的已计算长度。行 $r$ 在自己这一段排第 $r-s_i$，因此

$$
\begin{aligned}
\operatorname{pos}(r)&=p_i+r-s_i,\\
\operatorname{seqLen}_i&=p_i+q_i.
\end{aligned}
$$

B 和 C 的末行分别是 9 和 18。它们在各自片段中都排第九，逻辑位置却是 54 和 8。若把展平行号直接交给 RoPE，B 的新键会和过去 46 项使用不同的位置基准。即使正确分隔了两条请求，B 也已经出错。

## 设备内核为何不必为每一行二分查找

沿 [prepare_inputs](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1616-L1677) 看数据如何形成。主机先做长度前缀和，设备得到起点和 `idx_mapping`。[位置内核](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L377-L414) 让一个 Triton 程序实例负责一个请求，先用批内序号加载状态槽，从槽中读已有进度。再读取相邻的两个起点，直接知道要填哪个区间。上面的逆查询是读者从报错行反推请求的方法，设备可以从请求正向生成一整段位置。

词元来源还要单独处理。[预填充路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L300-L353)从状态槽存放的已知序列中取一段。B 从偏移 46 起取，C 从 0 起取。[补入采样结果的路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/input_batch.py#L460-L492)对普通解码的 A 写入此前生成的 16。把 B 和 C 对换却忘了更换 `idx_mapping`，两个区间依然都是九行，前缀和甚至一位不变。此时查各段首位置和第一个编号，比查形状更能发现问题。

## seq_lens 为什么只给每条请求一个长度

这批 `seq_lens=[19,55,9]` 表示各条序列在本轮结束位置达到的长度。B 的首行是位置 46，因果注意力只能读位置 0 至 46。即使 55 项键值都已经写好，仍需屏蔽八个未来位置。

给定这一段的查询长度 $q$、键序列长度 $L$ 和片段内行号 $j$，有效键的位置为 $0\le k\le L-q+j$。这就是查询比键短时靠右下角对齐因果掩码的含义。它同时需要两类长度。只看 $L$ 会让每个查询都看见末尾，只看 $j$ 会让查询失去前文。

[下一节](./pages.md)再看这些有效键究竟存在哪里。
