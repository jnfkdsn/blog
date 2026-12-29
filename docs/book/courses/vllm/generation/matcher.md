---
description: 用一个可分成不同词元的单词，区分语法编译、请求就绪、匹配器推进和真正终止。
keywords: vLLM、XGrammar、正则表达式、词表、上下文无关文法、GrammarMatcher
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import WordMask from './WordMask.vue'
</script>

# XGrammar 如何把输出格式编译成逐步变化的词表约束

调用方希望模型只回答 `cat` 或 `car`。按字符看，前两步没有选择，第三步才有两个分支。实际运行 Qwen3-1.7B，**第一步就有四个合法选项**。如果把第一步写死成字母 c，就已经改变了模型可以生成的序列。

这件事发生在模型和应用的交界处。应用约束的是一段文本，模型每次却给整个词表打分。vLLM 要把两者接起来，还得同时服务许多输出格式、生成进度都不同的请求。这个专题沿着一条请求的历史，研究三个相连的决定。哪些词元允许出现，模型在其中选择什么，已经提前计算的部分又有多少能成为下一次预测的依据。

## 同一段文本有多条生成路径

[混批实测](../../../../../examples/vllm/results/generation/mixed.json)里，名为 word 的请求使用正则 `(cat|car)`。引擎取出模型对第一项的分数以后，屏蔽掉不允许的词元。留下来的编号是 66、924、4616、6918，分别解码为 `c`、`ca`、`cat`、`car`。

这里可以把合法前缀画成一棵树。每条边表示接受一个词元，走过的字符数由这条边决定。选择一个完整的 `cat` 可以一步到达单词末尾，也可以先生成 `c`，再生成 `at`。通常用分词器编码一段已知文本只会给出一种切分。生成时却要考察词表中所有可行的延伸。

<WordMask />

形式上，设 $h$ 是已经生成的词元序列，$D$ 表示解码，$L$ 是允许的文本集合。暂时忽略结束标记。在这个 ASCII 例子中，词元 $v$ 可以保留，当且仅当还存在某段后缀 $w$，使得

$$
D(hv)\,w \in L .
$$

允许 $w$ 为空。一个词元可以横跨几个语法成分，检查首字符并不够。对一般分词器还要处理字节、空格和特殊词元，直接拼接界面上显示的字符串会丢失信息。[vLLM 的适配层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/backend_xgrammar.py#L71-L115)把词表宽度和分词器信息交给 XGrammar，普通正则与结构化标签还可能使用不同的特殊词元集合。

## 编译结果可以共享，解析进度属于请求

把词表里的每个词元接到已生成文本后面，重新解析一遍，代价很高。正则一例只需记住当前匹配到哪里。带嵌套的语法还需要记住返回到哪一层。例如一个词元跨过右括号之后又带了一个逗号，能否接受这个逗号，取决于刚刚关闭的对象外面还有什么。

[XGrammar 论文](https://arxiv.org/abs/2411.15100)利用了这项差异。对于给定的局部语法位置，许多词元在当前规则内就能确定去留，可以预先计算。另一些词元的判断需要访问更深的解析栈，留到运行时再做。共享栈的共同部分也使不同解析路径和回退更便宜。[跨规则的实例](../../inference-systems/decoding/masks.md)给出了需要检查外层状态的情形。

落到引擎里，有两种寿命不同的对象。

- [后端持有的编译器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/backend_xgrammar.py#L208-L238)启用了缓存。同一词表和语法可以复用编译工作。JSON Schema、正则、文法等入口各有自己的转换过程。
- [每次创建的匹配器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/backend_xgrammar.py#L125-L201)接收编译结果、停止编号和允许回退的步数。一个请求已接受 `c`，另一个还在起点。即使两者共用同一条正则，下一行掩码也不同。

`fill_bitmask` 询问当前位置允许哪些编号。`accept_tokens` 才把实际编号交给匹配器。连续查询两次同一状态，不能凭空多消费一个词元。

## 一条有语法的请求何时可以参加调度

[请求创建时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L117-L131)就可能进入 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`。[引擎核心](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L1323-L1337)启动语法初始化。通常 [StructuredOutputManager](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L163-L210)将编译工作提交给线程池，先把代表未来结果的 Future 挂到请求上。这样调度器检查其他请求时，无须阻塞在这一次编译上。

等到调度器[再看这条请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L4161-L4174)，它通过[请求属性](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/request.py#L46-L70)得到三种可能的回答。编译还没完成，暂时跳过。编译完成却返回异常，记录校验错误。只有拿到匹配器，才转入普通等待状态，和其他请求竞争本轮预算。实验为了固定同批成员，主动等这一组完成初始化才开始驱动引擎，不能从这份轨迹推断编译耗时。

为什么还要保留同步编译？在 [external_launcher 路径](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/structured_output/__init__.py#L61-L72)，不同张量并行进程各有调度器。若它们在不同轮次发现编译完成，就可能选出不同的请求，无法按相同次序参加后续集体通信。

## 合法前缀与完整答案

[词表实验](../../../../../examples/vllm/generation/lexicon.py)用同一后端分别接受 `cat` 和 `c`、`a`、`t`。只给匹配器指定一个结束编号 151645。两条路径读完单词后都允许它，真正接受它以后才报告终止。[逐步记录](../../../../../examples/vllm/results/generation/lexicon.json)里，允许结束和已经结束是两次观察。

整机实验故意只给 word 两个词元的生成额度。它先选 `c`，再选 `a`，以 `length` 结束。每一步都合法，调用方拿到的 `ca` 仍然不符合完整正则。消费结构化结果的程序还要检查结束原因和最终对象。

另一条请求此时没有任何格式要求。怎样保证它的词表分数没有被这份掩码一起改掉？这需要把语法的顺序和[模型的批内行号](./rows.md)对起来。
