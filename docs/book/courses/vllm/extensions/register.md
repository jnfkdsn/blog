---
description: 从模型注册到实际执行类，在仓库外接入按 KV 头分组的 Qwen3 权重。
keywords: vLLM、ModelRegistry、模型接入、Qwen3、模型接口
updated: 2026-12-30
pageClass: compact-tables
---

# 把一种新的权重格式接入 vLLM

同一个模型可以有两种交付方式。第一份文件将查询、键和值分别存放。第二份文件把使用同一个键头的两个查询头放在一起，后面紧跟它们共用的键头和值头。两份文件表达完全相同的计算。现在希望拿到第二份文件的用户也能直接调用 `LLM.generate`，不必在运行前另存一整份模型。

这个需求很适合用来认识 vLLM 的模型接口。我们知道正确的输出是什么，也知道**哪些计算根本不该改变**。如果解决文件布局问题需要重写调度器和注意力，先查一查是否选错了修改位置。

## 从配置里的架构名找到 Python 类

实验用 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 的 28 层真实权重。先由[转换程序](../../../../../examples/vllm/extensions/port.py)逐层重排，写成两个 safetensors 文件和一张名称到文件的索引表，同时把新目录的 `config.json` 中的 `architectures` 改成 `["GroupedQwen"]`。头数、词表、归一化参数、位置编码配置都沿用原值。

启动引擎之前，在可导入 `grouped.py` 的环境中执行

```python
from vllm import LLM, ModelRegistry

ModelRegistry.register_model("GroupedQwen", "grouped:GroupedQwen")
engine = LLM(model=grouped_dir, skip_tokenizer_init=True,
             dtype="bfloat16", enforce_eager=True)
```

左边的名字供配置查找，右边的字符串指向模块与类。字符串形式允许注册时先不导入实现。如果另起进程，执行模型检查和装载的进程也得能导入它。这里直接输入词元编号，重排目录里没有另复制分词器。[完整入口](../../../../../examples/vllm/extensions/port.py)还会显式指定架构，便于对同一目录切换三种装载器。

[注册表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/registry.py#L1325)需要先[检查候选实现的能力](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/registry.py#L1531)，例如能否生成。等到[创建模型](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/model_loader/utils.py#L80)，才需要从解析结果取得实际的类，传入 `vllm_config` 和当前模块的名称前缀。路径可导入、配置能解析，只说明引擎找得到实现。这里还从执行端 `runner.get_model()` 取回对象。[原生记录](../../../../../examples/vllm/results/extensions/native.json)是 `Qwen3ForCausalLM`，[新记录](../../../../../examples/vllm/results/extensions/packed.json)是 `GroupedQwen`，后者的恢复逻辑实际处理了 28 组权重。

## 一个生成模型向引擎提供什么

沿[原生类](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L428)向下读，可以把执行分成三件事。

- 构造函数从配置创建投影、注意力、前馈层和输出头。参数在这一步就有了目标形状。`load_weights` 随后消费一串名称和张量，填好这些位置。
- `forward` 接收展平的词元与位置，也能使用已经形成的输入嵌入。单卡常规路径返回各行隐藏状态。请求间的注意力边界来自引擎准备的执行上下文，模型不能把相邻两条请求当成一句长文本。
- 引擎选出要预测的行，再调用 `compute_logits`。因此文件里有完整的输出矩阵，并不要求每次都产生整个提示的分数。采样和请求结束仍由[前面学过的执行流程](../runner/rows.md)管理。

[外部类](../../../../../examples/vllm/extensions/grouped.py)继承这些行为，只覆盖装载入口。它产生一条原生类能读的张量流，再调用 `super().load_weights(...)`。这样能保留原来的参数检查和融合逻辑。若直接给某个 `Parameter` 赋值，就得自己处理那一层的切片、类型转换与装载记录。

这也划清了本次接入的范围。若新模型改变了 Q、K 的归一化顺序，就算能把文件全部翻译回来，沿用原生 `forward` 也会算出另一种函数。若它引入要跨步保留的新状态，还得说明引擎如何分配、复制和回收这份状态。继承来的能力标记不能替代这些验证。本次只验证单卡、普通生成下的布局变换。
