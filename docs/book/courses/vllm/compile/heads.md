---
description: 对照模式匹配器的输入和诊断，用局部形状改写验证归一化与旋转的融合机会。
keywords: vLLM、QKNormRoPEFusionPass、reshape、reshape(-1)、TorchInductor、完整 Qwen3
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import HeadMatch from './HeadMatch.vue'
</script>

# Qwen3 的 reshape 参数 −1 为什么会阻止 QK Norm 与 RoPE 融合

把[上节](./pattern.md)的控制组移到真实 Qwen3-1.7B，头数、宽度、$\epsilon$ 和旋转排列都对上了。启用 `enable_qk_norm_rope_fusion`，加载权重，完成一次冷编译。检查生成程序，归一化和旋转依旧分开。[三次 Pass 调用的匹配数](../../../../../examples/vllm/results/compile/on.json)都是 0。

<HeadMatch />

## 把模型、模板和编译器看到的形状并排放

[Pass 管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/pass_manager.py#L229-L269)在开关打开后先安排 `SplitCoalescingPass` 整理切分，再安装目标 Pass。这里的切分是一个张量怎样拆为 Q、K、V，与上一章划分整张图的区间是两件事。两组引擎都显式保留旋转算子，避免同时改变[旋转的实现选项](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/compilation.py#L1527-L1544)。沿联合投影的输出找到 `split_with_sizes`，接着在 Q 和 K 分支各遇到一次 `reshape`。

| 来源 | Q 进入 RMSNorm 的形状 | K 进入 RMSNorm 的形状 |
| --- | --- | --- |
| [实际输入图](../../../../../examples/vllm/results/compile/before.txt) | `[T, -1, 128]` | `[T, -1, 128]` |
| [注册程序](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L121-L152) | `[T, 2048 // 128, 128]` | `[T, 1024 // 128, 128]` |

人读第一行时会自动算出 16 和 8。匹配器正在比较调用的参数，源图里表示“推导这一维”的整数还在。注册时[把 view 统一为 reshape](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L182-L192)解决了算子名不同的问题，常数参数仍有区别。另一次单独使用 PIECEWISE 的[匹配器诊断](../../../../../examples/vllm/results/compile/matcher.txt)直接报告 `view -1!=16`。要验证它能否解释当前整模记录，还需要一次只改变这两处的干预。

## 保持行数动态，只消去已知的头数

Q 的输入有 $2048T$ 个元素。若新形状是 $[T,h,128]$，对本次非空输入有

$$
128Th=2048T .
$$

约去 $T$，解得 $h=16$。K 分支同理得到 8。若 $T=0$，这个消元不成立，而且推导维和零元素组合可能本就有歧义。若张量并行改变本地投影宽度，也要依据本地切片重算。

[实验代码](../../../../../examples/vllm/compile/compiler.py)只在当前进程的 Pass 入口检查这种图。它要求上游确实是按指定宽度切分的前两支，下游只有归一化使用这个值，保留第一个符号参数，仅用相应分支宽度除以 128 替换 `-1`。可以直接比较[修改前](../../../../../examples/vllm/results/compile/before.txt)、[刚改完](../../../../../examples/vllm/results/compile/edit.txt)与[应用模式后](../../../../../examples/vllm/results/compile/after.txt)的首段。对照组与干预组使用独立的空缓存目录，首段进入实验前的图逐字节相同。

## 两次匹配怎样覆盖 28 层

[改写组](../../../../../examples/vllm/results/compile/heads.json)的三个记录变成了 1、1、0。第一段从词嵌入开始，包含一次投影和旋转。中间段从上一层注意力输出开始，也包含一次。最后一段停在主干末尾，没有下一层的 QKV。重复的中间段在这次构建里复用了编译结果。第 23 章会用[另一次冷启动的逐次记录](./sharing.md)检查编译器在哪里提前返回，以及每一段最终指向哪份产物。

第一次部署时真正关心的是每批跑了什么。加载改写后的程序，再用 A 和 B 跟踪一次，[时间线](../../../../../examples/vllm/results/compile/trace-heads.txt)中出现 28 次 `fusedQKNormRopeKernel`。[只开选项的同一批次](../../../../../examples/vllm/results/compile/trace-on.txt)没有一次。这样才能把模板在两个不同子图上生效，与模型在 28 层消费变换结果联系起来。

只想复查匹配变化时，可在[读者工程](../../../../../examples/labs/index.md#vllm)运行 `python3 compile/read.py --case fusion`。自行采集也只需 `on` 和 `heads` 两组。它们能检验 Pass 和后继分数，若要数设备调用，仍需上面的两条时间线。

这次改写是为了定位阻碍匹配的条件。若要把它变成通用规则，还要识别本地头数、验证变形合法性，并检查[原地覆盖是否会破坏其他使用者](./alias.md)。
