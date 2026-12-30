---
description: 从返回类型反推模型需要保留的计算，辨认执行模式、池化任务和实际模型类。
keywords: vLLM、PoolingRunner、嵌入模型、交叉编码器、模型路由
updated: 2026-12-30
pageClass: compact-tables
---

# 嵌入、重排和生成怎样共用模型执行器

检索系统里有两份候选文档。一份写着北京是中国的首都，另一份介绍编译器。用户问中国的首都在哪里。可以先把每份文档各自编码成一个向量，存入索引。查询到来时只需再计算一个向量，就能取出最相近的候选。还可以把问题分别和两篇文档组成两段输入，让模型逐对判断相关性。

两种方法都给文档排了序，**能提前计算的部分**却截然不同。第一种里的文档向量对不同问题通用。第二种里的文档词元可以直接注意到问题，换了问题，文档段的隐藏状态也可能改变。大规模检索常把前者用于召回，再让后者给少量候选重排。

## 接口名还没有确定计算方式

沿 [vLLM 的离线接口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/pooling/offline.py#L217)读，`embed` 调用 `encode`，本例为每条文本返回一个 `EmbeddingRequestOutput`。`score` 返回的是 `ScoringRequestOutput`，其中只有一个分数。但仅凭这个标量看不出是拿两个向量比较，还是联合编码。[打分入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/pooling/offline.py#L409)会查看模型的池化任务，选择相应的输入输出处理器。交叉编码器这条路径还要求模型只有一个输出标签。

[本章的两次启动](../../../../../examples/vllm/extensions/pooling.py)都指定 `runner="pooling"`。执行端取得的模型分别为

| 权重 | 运行中的类 | 这次任务读到的结果 |
|---|---|---|
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `Qwen3ForEmbedding` | 每条文本 1024 个分量 |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | `Qwen3ForSequenceClassification` | 每个问题与文档的组合一个分数 |

前者在本次调用中使用 `embed`，后者由 `score` 走单标签分类。执行器类型、模型能做的任务、调用者要求的输出，这三项要分别确认。比如按词元返回向量的 `token_embed` 也属于池化执行路径，却不能把整段文字压成一行。

## 在前向之后分开

[嵌入](../../../../../examples/vllm/results/extensions/embed.json)和[打分](../../../../../examples/vllm/results/extensions/score.json)的实测记录里都能看到熟悉的 `vllm.v1.worker.gpu.model_runner`。同一个 Model Runner V2 仍然要接收调度结果，找到请求状态槽，拼接不同长度的输入，执行主干。对于因果模型，一段很长的输入分两次前向，第二段还得读取第一段的注意力历史。

变化出现在[模型前向之后](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2600)。执行端把隐藏行交给 `PoolingRunner.pool`。它拿到每条请求的结果以及一组完成标记，再安排复制和返回。这里不需要为生成下一项而投影整个词表，不需要给每条请求抽样，也没有把新编号加入队列后的下一轮解码。

少了自回归循环，不意味着一次前向就能结束所有请求。重要的分界是输入是否已经处理完。下一篇的三次前向中，有两次会为同一个问题和文档算出分数，只有后一次可以作为答案。
