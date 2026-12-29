---
description: 从 1 GiB 的行数估算追到验证器的切片、状态槽和分数回传，说明自适应压缩为什么不能直接沿旧边界分块。
keywords: vLLM、分块验证、词表投影、logprobs、DraftLogitsCache
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import ChunkCut from './ChunkCut.vue'
</script>

# 分块验证怎样限制词表临时空间并保持请求边界

每多验一项，除了模型前向多处理一行，还需要处理一整行词表分数。在 Qwen3-1.7B 上，若某个中间结果按 FP32 保存，一行需要 $151936\times4=607744$ 字节。512 条请求各有两个草稿和一个额外位置，仅这样一张矩阵就需要约 890.25 MiB。草稿只占几个编号，验证的临时空间却可能接近一 GiB。

## 行数有上限，切口有条件

[RejectionSampler](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L30-L64)用 1 GiB 除以一行 FP32 分数的字节数，再向下取整。本例为 1,766 行。这个值用于决定一次处理多少行。传给采样器的目标 logits 已经存在，分块主要限制后面的处理规模，不能把它理解成全进程的显存上限。

把行数上限缩到 5。四条请求的预测长度分别为 3、1、7、2。前两条合起来还有一个空位，能否从第三条请求借一行？

一次验证沿一条候选链进行。第一项能否通过会决定后面哪些分数有效，额外预测也只属于真正的链尾。如果把第三条请求切成两段，各段独立调用验证器，前段末行会被当作额外预测，后段又丢掉了到达它的条件。想跨块延续，需要另一套能传递这些状态的实现。

<ChunkCut />

[上游用例](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/worker/test_gpu_rejection_sampler_chunking.py#L68-L76)刻意让第三条单独超过上限。它仍独占一块。每次从当前起点尽量装满完整请求，至少取一条，才能保证循环前进。

## 哪些索引要重新从零计算

换用四条都能放下的请求，长度为 3、1、4、2。前缀和为 `[0,3,4,8,10]`。上限仍为 5。第二块只有第三条请求，占原始预测行区间 $[4,8)$。进入[分块循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L364-L397)之后，

- 目标分数、词元编号、位置都取原来的第 4 到第 7 行。新视图的行号从 0 开始，预测边界从 `[4,8]` 减去 4，得到 `[0,4]`。
- 若原状态槽为 `[7,2,9,1]`，新视图里第 0 条请求仍查槽 9。请求的随机种子、温度和草稿分数不会跟着分数矩阵一起搬到槽 0。逻辑位置的**值**也不能减去 4。
- 需要回传 logprobs 时，要从同一块的实际选择找出相应行。请求要原始分数还是处理过的分数，决定读取哪一份 logits。

这里的 `raw_logprobs` 有一条容易错过的边界。[运行器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1821-L1853)已经原地施加了语法掩码，[拒绝采样器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L338-L389)才在输入和经过采样参数处理的分数之间选择。以[国家名之后的句点](./verify.md)为例，语法只留下这一列，归一化后的概率为 1，对数概率为 0。想复查 41.47%，需要像[采集程序](../../../../../examples/vllm/generation/capture.py)一样在掩码前另取模型分数。

分片缓存还有另一层映射。[草稿分数的存储](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/draft_logits.py#L80-L102)允许只保留本秩负责的行。某请求被跳过一轮后，旧缓存行可能已经换了主人。光看槽到行的正向映射不够，还需要[反查行的当前持有者](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/draft_logits.py#L57-L77)。否则即使提议编号没变，残差计算也可能减去另一条请求的分布。

## 自适应验证为什么走单块路径

上一页四行预算的例子中，变长分配可能在 GPU 上把预测边界从 `[0,2,4]` 变成 `[0,3,4]`。在[部分压缩的主机路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L487-L525)里，CPU 还有可能保留压缩前的预测前缀和 `[0,3,6]`，只把总行数平均摊给待验证的请求以准备缓冲区。

此时按 CPU 旧边界切片甚至可能超过有效行数。解决办法是在[建立自适应验证管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L800-L811)时就传入预测行数上限。总量先受限，[验证器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L337-L350)整批处理，真正的请求边界由设备上的前缀和决定。分派策略和内存策略在这里相互制约。

这里的“分块”只改变工作集。论文中的整块验证则改变候选链的联合接受与重采样规则。两者都可能提高效率，正确性依据完全不同。检查源码时先看调用的是同一个 `_verify`，还是切换了[接受算法](../../inference-systems/speculation/coupling.md)。
