---
description: 从 FX 的算子重载名查到分段包装器，区分可编译区间、捕获次数与一次执行的提交数。
keywords: vLLM、splitting_ops、PiecewiseBackend、CUDAGraphWrapper
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import SplitKnob from './SplitKnob.vue'
</script>

# 改变旋转位置编码的切分点，重放次数怎样变化

假设要单独更换旋转位置编码的实现，希望它留在编译区间外。沿用其余配置，只在 `splitting_ops` 末尾加上 `vllm_ir::rotary_embedding`。重新启动，[分段数](../../../../../examples/vllm/results/compile/cut.json)还是 57。连第一段里旋转的位置都没变。

## 切分规则匹配的是哪一个名字

在[还未切分的图](../../../../../examples/vllm/results/compile/backbone.txt)中，节点的目标为 `torch.ops.vllm_ir.rotary_embedding.maybe_inplace`。这里有两个识别步骤。

1. [should_split](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/partition_rules.py#L14-L35)只处理调用函数的节点。若目标是整组重载的入口 `OpOverloadPacket`，它取这个入口的限定名。
2. 当前目标已经是一个具体的 `OpOverload`。实现读取 `target.name()`，同时还尝试拼接重载名。对这个非默认重载，前一个值已经包含 `.maybe_inplace`。代码没有另外去掉后缀再查一次。

[实际目标、返回名称和判定](../../../../../examples/vllm/results/compile/overload.json)在 `decisions` 中。把切分表最后一项换成 `vllm_ir::rotary_embedding.maybe_inplace`，此次判定为真。第 22 章的 Pass 看见的却是 `rotary_embedding.default`。两次观察之间，编译器已经处理了可原地修改的调用。改切分表要在执行切分的那一层找名字。

<SplitKnob />

旋转之后、写 KV 以前还有变形和输出准备。新切分点与原有边界之间存在普通计算，28 层便各多出一个独立处理的区间和一个普通区间。总数变为 $57+2\times28=113$。若两个边界紧邻，这个加法就不成立。

## 子模块怎样变成运行时调用

父图现在只需把各段的结果接起来。编译时，[PiecewiseCompileInterpreter](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L669-L763)沿这份父图访问子模块。从输出节点的 `example_value` 可以得到后续节点所需的示例值，因而能继续解释父图。遇到要编译的子模块，它还会找出参数中哪些是符号整数，创建 `PiecewiseBackend`，替换原来的子模块入口。

这个对象负责[按运行尺寸选择编译好的实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/piecewise_backend.py#L348-L375)。在本例的配置下，[外面再包一层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L615-L665) `CUDAGraphWrapper`。这样同一份父图既能在准备阶段调用编译程序、记录它提交的 GPU 工作，也能在服务阶段命中已录好的设备图。新切开的旋转与注意力仍会执行，只是没有按这套方式单独包成可重放的普通段。

本次为每个普通段准备九种提示规格，另有三种整段解码规格。原来记录 $29\times9+3=264$ 次，现在记录 $57\times9+3=516$ 次。首批只选其中一种规格，所以只重放 57 次。下一批整段解码依然只重放一次。[基线](../../../../../examples/vllm/results/compile/cold.json)与[新记录](../../../../../examples/vllm/results/compile/overload.json)都列出了启动计数和逐步观测。

## 多出一个边界的代价

切分给了单独替换旋转的机会，同时截断了归一化与旋转之间的融合机会。一次重放也可能短到只含少量工作。对照输出还有一处意外。A 的整行分数没有改变，B 的最高分编号相同，整行却有 131266 个分量改变，[最大绝对差为 0.3125](../../../../../examples/vllm/results/compile/numerics.json)。要判断这次改动值不值得，光数重放次数和比较最后的编号都不够。

本次没有使用 Inductor 内部分区或可中断捕获。前者的分界由更下游的编译过程处理，后者允许在捕获中途退出执行特定操作。[官方编译设计](https://docs.vllm.ai/en/latest/design/torch_compile/)介绍了不同配置。下面的 Qwen3 实验仍固定本次的后端路径，[研究发生在一个普通段内部的变换](./pattern.md)。
