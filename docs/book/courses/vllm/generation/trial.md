---
description: 沿同步裁剪和异步占位两条路径，追踪前一轮的确认、候选前缀上的掩码以及真正生效的语法状态。
keywords: vLLM、异步调度、投机解码、回退、deferred_step
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import TrialPath from './TrialPath.vue'
</script>

# 并行验证多项草稿时，匹配器怎样试读和回退

生成 `123456789`，目前只确定了 `1`。查表算法给出两项草稿 `2` 和 `8`。第一项可以接受，第二项显然违反格式。引擎要在同一次模型前向中检查两项，必须提前准备好“已经接受 `12` 后”的掩码。但模型还没有验证 `2`。一旦它选择别的词元，语法就不能停留在 `12`。

这里有两个不同的时间尺度。跨轮次，匹配器跟随已经确认的输出。一次验证内部，它可以临时沿着草稿往前走。两种推进都使用同一个匹配器。

## 先取掩码，再试读草稿

[第二轮记录](../../../../../examples/vllm/results/generation/async.json)中的 B 恰好拿到了上述两个草稿。为便于阅读，本页用数字字符表示词元。对于这份 Qwen3 词表，字符 `0` 到 `9` 的编号为 15 到 24。

| 要预测什么 | 生成掩码时的前缀 | 允许的词元 | 试读的结果 |
|---|---|---|---|
| 第一项 | `1` | `2` | `2` 成功，前进一次 |
| 第二项 | `12` | `3` | `8` 失败，状态不动 |
| 额外一项 | 不存在合法的 `128` | 整行放行 | 不再尝试 |

第三行放行看起来有危险。要使用它，验证器必须先通过第二项。第二行已将 `8` 的目标分数屏蔽，正常的逐项贪心验证到此就结束了。第三行即使产生很高的分数，也没有一段已接受的历史可以支持它。这个结论依赖前两行确实按正确的请求、正确的位置施加了掩码，也依赖验证器只保留连续通过的前缀。

<TrialPath />

在[小批次的生成循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L419-L477)中，先为当前状态填一行，再试读该行要验证的编号。自回归路径在草稿末尾多安排一个位置，即使没有下一项草稿，也要为“全部通过后再选一项”准备掩码。遇到非法词元或填充标记，后续槽位不再推进。循环结束只撤回**成功推进的次数**。B 在试读时前进一次，撤回一次。

[匹配器实验](../../../../../examples/vllm/results/generation/lexicon.json)直接复核了这一步。`validate_tokens([17,23])` 返回 `[17]`，之后仍然只允许 17。主动接受 17，下一项变成 18。撤回一个词元，允许集合恢复为 `[17]`。这次真正改变请求状态，要等调度器收到验证结果，处理停止条件，再把留下来的编号交给[正式的接受操作](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L486-L506)。B 最后追加字符 `2` 和 `3`，即编号 `[17,18]`。

## 同步与异步为什么会验证不同数量的行

再看 C。它拿到 `9`、`3`，第一项就失败。后面虽然有个 `3`，也不能跳过 `9` 把它单独拿来用。

这种依赖可以直接检验。把正则放宽为 `1[29]3456789`，[对照记录](../../../../../examples/vllm/results/generation/branch.json)里 C 仍然提出 `9`、`3`。现在第一行同时允许 `2` 和 `9`，目标模型选择了 `9`。这时第二行确实是在已接受的 `19` 后验证 `3`，整轮交付 `934`。

回到只允许 `123456789` 的原实验。现在保持语法不变，比较引擎在什么时间知道 `9` 不合法。

同步调度时，[调度器接收草稿](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3385-L3403)，随后安排下一批。[trim_spec_tokens](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L328-L351)保留合法前缀，再多保留首个不合法的草稿位置。因此 C 留下 `9`，去掉 `3`。这样验证器仍在第一个分歧处给出修正结果。若从纯算法考虑，已知第二个位置不可达，甚至可以设计别的计算方式。这里描述的是该版本实际提交的行。

异步调度允许先提交。第 17 章的[延迟采样](../overlap/grammar.md)在这里还需要处理真实的草稿编号。`AsyncScheduler` 为 C [先填两个 −1](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/async_scheduler.py#L19-L62)。第二批的执行端已经有上一轮提议的 `9`、`3`，能够直接组织输入。主机若在此时删除后一个槽，掩码、验证分数和已经安排的输入就会采用不同的长度。[回填时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3405-L3430)只允许按原来的槽数截取或补齐。

对读[同步](../../../../../examples/vllm/results/generation/sync.json)与[异步](../../../../../examples/vllm/results/generation/async.json)的 `steps[1]`。A 的两项都合法，B 的末项不合法，两者各有三行输入。C 分别有两行和三行。全批分别提交 8 行和 9 行，C 得到的修正结果都是 `2`。同步路径提前减少了工作量，这组记录没有比较谁的运行时间更短。

## 等待的粒度是一次采样调用

用 `events` 还原异步的这几次主机调用。第二批已进入准备注意力输入的代码，第一批才完成调度器回写。然后生成第二批掩码，第二批才采样。这里的 `forward` 记录了主机进入执行端的位置，不能拿来断言 GPU 已经算完。

[触发等待的条件](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/async_scheduler.py#L34-L47)来自需要输出约束且还有旧输出占位的请求。普通请求自己不需要这道等待。但[核心暂存的是一整次执行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L785-L820)，没有把同批的自由生成拆出来先采样。混批实验的 free 也随整个批次一起等。

解除等待时，[核心检查队列](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L855-L886)中是否还有与暂存批共享请求的批次。更深的队列里，仅仅收回最老一批未必足够。若只有互不相交的旧批次，也无须把整条队列清空。

以上推导假定从回答的第一项就执行约束。若模型把推理过程与最终回答分开，草稿可能跨过推理结束标记。[边界计算](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L265-L326)分别确定从哪里开始把词元交给语法、从哪里开始限制预测。隐式结束时，两处甚至可以相差一项。判断是否该屏蔽一行，还要知道这行属于哪一段文本。
