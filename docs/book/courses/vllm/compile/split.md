---
description: 从相邻切分点、跨层区间和多返回值的处理推导分区，比较两版注意力的职责。
keywords: vLLM、split_graph、分区、注意力
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Segments from './Segments.vue'
</script>

# VllmBackend 怎样把 28 层主干分成 57 段

将主干按解码层切开很容易，每层都接收隐藏表示，交给下一层。这样的划分却会让每一段都遇到同一个困难。注意力要根据当前批次读页表，某些执行路径还需要临时准备元数据。若希望这些步骤能灵活执行，同时反复重放前后的矩阵运算，用哪一层的边界都隔不开它们。

vLLM 在这里选择了另一条边界。它把必须单独处理的算子标出来，让两个边界之间的计算尽量连在一起。结果是一个常见的普通段从某层的**后半部**开始，到下一层的**前半部**结束。

<Segments />

## 沿节点顺序分配子图编号

这次沿用上游的[切分配置](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/compilation.py#L1313-L1366)，实际名单见 [cold.json 的 split](../../../../../examples/vllm/results/compile/cold.json)。在 [split_graph](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L537-L610) 中选取一小段，先忽略形状和取元组元素这两类特殊节点。

| 原图中的调用 | 分给哪段 | 原因 |
| --- | --- | --- |
| 嵌入、归一化、QKV 投影、旋转、准备输出 | 0 | 到这里都能一起编译 |
| 第 0 层写 KV | 1 | 第一个切分算子 |
| 第 0 层注意力 | 1 | 与前一个切分算子紧邻 |
| 合并头、输出投影、前馈网络、下一层投影和旋转 | 2 | 从一个边界走到下一个边界 |
| 第 1 层写 KV、注意力 | 3 | 第二组相邻的切分算子 |

实现遇到切分算子就先将编号加一。若下一个也是切分算子，当前节点分配完再把计数退回一步，下一次加一就还在同一段。若后面是普通节点，计数继续前进。切分后要保持原有顺序，尤其是[上一节](./dependency.md)里依靠输出参数传递结果的调用。

本例首尾都有普通计算。28 组注意力之间有 27 个间隔，加上首段和末段，得到 29 个普通段。两类相加是 57。这个推导要求边界之间确实还有计算，不能直接套在任意有 28 层的模型上。

## 分界处能传递什么

分图要为每个子模块重建参数表。在一段中执行 `q,k,v = split(x)`，若把三个取元素操作都留给后面的消费者，跨段传递的就会是整个元组。这里用的独立编译接口对输入形式有约束。实现把从前面节点取元素的 `getitem` 分回产生元组的那段，后面接收各个张量。

[形状的处理](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L463-L535)也有类似考虑。`x.size()` 返回一个对象，里面可能既有常数又有符号整数。把它分解成每一维，维数固定的部分直接给出整数，动态部分交给 `sym_size`。只询问一维的 `x.size(dim)` 本来就能传递，无需拆开。

还有一种极短的间隔只包含一次分配。单独捕获它可能录不到设备计算。[合并逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L423-L461)尝试把它移到前一普通段。若分配依赖一个更晚才产生的值，例如下一段确定的长度，提前分配就用不到正确的形状，必须放弃。分段数量最终应从生成的子模块清单确认。

## 两版引擎给出的 57 段

[两次实际编译的第 1 段](../../../../../examples/vllm/results/compile/versions.txt)都收到了 Q、K、V 和输出缓冲。0.11.2 的图里只有一个注意力调用。沿着当时的[注意力入口](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/attention/layer.py#L932-L962)进入 [FlashAttention 后端](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/attention/backends/flash_attn.py#L602-L631)，还能找到 `reshape_and_cache_flash`。写入封在了后端内部。

0.36.0 这份图把写入提到了外面，额外的依赖边也清晰可见。两次调用仍相邻，因而只占一个区间。相同的分段数掩盖了一次职责迁移。若在外部统计更新调用，旧图上会少算所有这些写入。两次构建的环境与实现均有差异，这里只比较图中的工作范围。

[下一节改变一个切分位置](./cut.md)，看原本相连的运算怎样各自进入运行时。
