---
description: 沿一条以 error 结束的请求，分辨语法编译失败、空掩码、正常停止与长度截断。
keywords: vLLM、停止词元、空集合、XGrammar、finish_reason
updated: 2026-12-29
pageClass: compact-tables
---

# 停止词元与语法约束冲突时，为什么没有合法输出

要求输出 `123456789`，同时把 `2` 的编号列入 `stop_token_ids`。直觉上，引擎会先生成 `12`，然后在 `2` 处停止。实测却只顺利生成了第一项。第二次预测的 151,936 个分数全部变成了负无穷。

## 同一个编号进入了两处逻辑

单看调度器的 [check_stop](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/utils.py#L98-L123)，上述推测很自然。每追加一个词元，检查它是否属于指定的停止编号。若属于，就结束这条生成。这个检查发生在得到采样结果以后。

但 [SamplingParams](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/sampling_params.py#L659-L668) 还把指定编号并入 `all_stop_token_ids`。[构造语法时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L187-L207)，管理器已经把这组编号传给了后端。XGrammar [创建匹配器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/backend_xgrammar.py#L191-L201)时用它覆盖停止集合。匹配器把 17 当作一种结束信号。此时文本只有 `1`，还没有到允许结束的状态。

于是出现矛盾。要补完整段文本，只能继续读数字 `2`。这份分词器把它编码为 17。匹配器此时又不能接受用来结束的 17。其他词元也都不符合要求。

## 先在模型之外重现空集合

[复现程序](../../../../../examples/vllm/generation/lexicon.py)使用本地分词器和 vLLM 的 XGrammar 适配层。分别创建两个匹配器，接受同一个 16，即数字 `1`。只改变停止编号集合。

| 停止集合 | 下一项允许的编号 |
|---|---|
| 仅 151645 | 17 |
| 151645 和 17 | 空 |

[两次填表结果](../../../../../examples/vllm/results/generation/lexicon.json)已经不同。到这里既没有模型，也没有投机验证。问题起于这组语法、分词器和停止编号的组合。正则本身可以成功编译。

再看[引擎运行](../../../../../examples/vllm/results/generation/conflict.json)中 A 的第二轮。`mask.allowed[0]` 为空，`device.kept[0]` 为 0。这个样本在全负无穷的行上产生了编号 0，后端拒绝接受它，[调度器把请求标为错误](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2843-L2855)。在这条离线 DELTA 返回路径上，最后一段仍带着编号 0。**空集合没有合法的抽样分布**。0 只是这次运行中观察到的值，不能把它当作通用的错误码，更不能把最后这段当作有效文本。

## 提前结束应该由谁控制

若要的是完整的九位数字，给语法留下走到终点的路径，再给足生成额度。若只想取前两项，可以明确使用长度上限，并让调用方知道收到的是一个前缀。若想在某个分隔符处结束，则应检查正文能否先完整匹配，分隔符究竟是文法内的字符还是文法外的停止信号。

[长度对照](../../../../../examples/vllm/results/generation/limit.json)生成 `12` 后以 `length` 结束。[另一条自由续写](../../../../../examples/vllm/results/generation/stop.json)确实在 17 处以 `stop` 结束。它们交出的编号相同，第三批能否提前安排却不同。第 30 章会沿[已提交的第三批](./stop.md)追到资源释放。

这一例特指 vLLM 0.36.0、XGrammar 0.2.9、这份词表与按编号停止的接口。按字符串匹配的停止条件可能跨越多个词元，不能据此推断它也会清空语法掩码。
