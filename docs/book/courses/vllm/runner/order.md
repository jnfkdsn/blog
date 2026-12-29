---
description: 用两条请求复现只按长度排序的错误，再区分提示身份、等长解码资格和注意力后端的分段规则。
keywords: sort_batch_req_ids、split_decodes_and_prefills、decode_query_len、uniform decode、speculative decoding
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Order from './Order.vue'
</script>

# 解码与短提示混排时，排序怎样影响注意力分段

“提示”和“解码”有时指请求正在做什么，有时指后端该用哪套内核。这两个判断常常一致，到了单行尾段和投机验证就会分开。

一条首次出现的单词元提示和一条有 16 项前文的单行续写，输入形状完全相同。前者开头没有历史。后者即使追加的仍是用户给出的提示，计算也已经很像一次解码。模型运行器要保留这两层含义，才能既读对编号又选对执行方式。

## 预填充状态和等长解码资格的区别

[批次状态收集](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1486-L1540)先比较已完成的预填充量和本次预填充长度。若前者较小，这条请求就在预填充。没有预填充上下文并行时，还会单独看一个例外。已有非空上下文且本轮只延伸一项新输入，可以按解码形状处理。此处判断新增项时会扣掉草稿占据的行。

[源码实验](../../../../../examples/vllm/runner/classify.py)在 CPU 上调用原版的收集函数，提供它读取的最小状态。表中每次只放一条请求，最后一列是预分派函数给出的每请求等长行数。

| 已算 | 本次预填充长度 | 新行 | 仍在预填充 | 可用的等长行数 |
|---:|---:|---:|---|---|
| 0 | 1 | 1 | 是 | 无 |
| 16 | 17 | 1 | 是 | 1 |
| 16 | 16 | 1 | 否 | 1 |
| 16 | 18 | 2 | 是 | 无 |
| 16 | 16 | 2 | 否 | 2 |

多请求还须检查行数相等。若 $R$ 条请求最大长度是 $m$，每条都不超过 $m$，总和等于 $Rm$ 时才可能每条都达到 $m$。[等长检测](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/utils.py#L1103-L1120)利用这个条件。资格与形状都满足，也只是为后面的执行选择提供输入。本专题用 eager 运行，没有据此重放 CUDA Graph。

## 两行验证与一行尾段为何不能简单按长度升序

现在换到另一项判断。后端拿到同一批内的若干段，想把前面一组形状规则的查询交给解码路径，剩下的交给预填充路径。取每请求两行的解码规格。D 带一项草稿，模型要算两行来验证和继续预测。T 恰好剩最后一个提示词元。

[排序键](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2747-L2759)依次看请求是否缺少非空草稿、行数是否偏离解码规格、最后才比较行数。按 Python 元组从小到大比较，有草稿的排在前，同组符合规格的优先，其余再按长度排。若全相同，保留原字典的相对顺序。D、T 的正确顺序为 2 行在前，1 行在后。

<Order />

关键在[分段器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/utils.py#L1026-L1067)。取阈值 2、要求解码段等长、允许短延伸走解码。在这两个没有填充的例子里，首段长度没有超过阈值，分段器就以它为参照，找到第一条不同长度的请求，把那里和后面的请求都交给另一段。它没有再查哪个请求带了草稿。

若 T 跑到最前，两边仍是一条解码、一条预填充，总行数也仍是三。错误藏在请求归属和两段的行数里。把 D 扩成八条，正确划分为 16 行加 1 行，错误划分为 1 行加 16 行。复杂的调度条件最后可以收缩成一个极小的接口约定，**分段器依赖有意义的首段和连续排列。**

## 从排序测试到后端分派的证据范围

运行 `python3 runner/read.py 11` 查看[原函数的输出](../../../../../examples/vllm/results/runner/classify.txt)。安装固定版后可以运行 `python3 runner/classify.py`，只替换送进分段函数的排列。脚本构造了合成元数据，与[上游测试](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/worker/test_gpu_batch_ordering.py#L1-L48)采用同一类边界，没有提交投机请求。把长度从 2 改为 1，两者无法再靠长度分开。关闭等长要求，分段器采用的判据也会改变。

实际影响还取决于后端。[FlashInfer 的构造器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/attention/backends/flashinfer.py#L1915-L1936)在一部分配置下要求等长，在另外一些分支允许变长。不能把这个反例直接归到所有注意力实现，更不能由分类变化推定模型一定生成了错误答案。下一节追踪同一排列对采样行的另一项约束。
