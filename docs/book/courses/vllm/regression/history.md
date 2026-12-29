---
description: 从一项上游修复还原整图与分段图的候选查找。用四条等长请求重现漏选，再用混合批次检查修复的适用范围。
keywords: vLLM、CUDA Graph、回归测试、等长解码、候选查找
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import LadderSearch from './LadderSearch.vue'
</script>

# CUDA Graph 分派时，两套捕获规格为何要分开查找

给每条请求提议两个 token，目标模型连同原来的一个输入位置，一次验证三行。四条这样的请求合起来是十二行。这里每一行对应一个输入位置。引擎已经为这种等长解码捕获了能容纳六条请求的整图，实际却选择了一个十六行的分段图。

如果把最后生成的文本交给测试程序，两条路径可能都会通过。即使加一条断言，要求「确实重放了 CUDA Graph」，依然分不出差别。要复现这次[上游修复](https://github.com/vllm-project/vllm/commit/c74dd2d208389305e3a6ced992ee0632f939c0a0)针对的回归，得先知道图管理器答应给调用方什么。

## 等长解码和混合批次各有哪些可用的图

沿用[第 24 章的批次描述](../compile/desc.md)。在 `FULL_AND_PIECEWISE` 模式下，本例优先为等长解码选择整图。没有适用的整图时，还可以把部分计算交给分段图。分段图按总行数补齐，在图段之间处理真实批次。整图还要满足捕获时约定的请求形状。

上游测试给出一组行数 1、2、4、8、16、24，最多八条请求。分段图直接采用这些行数。旧代码为三行一组的整图把各档向上取整到三的倍数。1 和 2 都变成 3，4 变成 6，8 变成 9，16 变成 18，24 原样保留。去重后两列候选在 9 到 18 行之间错开了。

| 真实输入 | 整图最小容量 | 分段图最小容量 |
|---|---|---|
| 三条各三行 | 9 行，三条 | 16 行 |
| 四条各三行 | 18 行，六条 | 16 行 |
| 两条共十二行，长度不同 | 无兼容整图 | 16 行 |

第二行有两种合法执行方式。选择整图要多处理两个填充位置，却能把更多工作放进同一次重放。这里研究的是优先级有没有兑现。哪条路更快还需计时。

<LadderSearch />

## 旧索引怎样让一张图消失

[修复前的建表代码](https://github.com/vllm-project/vllm/blob/4af586e185b028acf08312a4dee381b5998a137e/vllm/v1/worker/gpu/cudagraph_utils.py#L294-L309)取所有捕获行数的并集。表中每个输入行数只看到并集中第一个足够大的规格。9 之后紧接 16，于是 10 到 16 都指向 16。等到 [dispatch](https://github.com/vllm-project/vllm/blob/4af586e185b028acf08312a4dee381b5998a137e/vllm/v1/worker/gpu/cudagraph_utils.py#L411-L437) 检查十二行的兼容性，十八行整图已经被排除在外。此时把整图的优先级再提高也没有用。

反方向也会出错。两条请求分别有两行和三行，合计五行。并集的下一档是六行，只有整图。等长条件不成立，整张候选表耗尽，返回 `NONE`。原本可用的八行分段图丢了。

[修复](https://github.com/vllm-project/vllm/blob/c74dd2d208389305e3a6ced992ee0632f939c0a0/vllm/v1/worker/gpu/cudagraph_utils.py#L288-L306)为每类图单独填区间。输入十二行时，先得到十八行整图，再得到十六行分段图。同一模式下若有几张总行数相同的图，还要把它们一起放进候选，交给兼容性谓词挑选。**只有当较小的规格能替代较大的规格时，才可以用一次向上取整删掉其余候选。** 两种图在输入限制和优先级上都没有这种替代关系。

## 从一次修复提取能长期使用的测试

课程固定的 0.36.0 又调整了[索引结构](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L390-L425)。等长查询以每条请求的行数、有效 LoRA 数和微批数分组。查表时把待执行的总行数除以每条的行数向上取整，用所需容量查解码图，再用[兼容性检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L567-L602)核对实际请求条数等条件。若总行数经过跨卡填充，或者各卡如何切分请求有别，只查总行数尤其危险。

保留下来的测试可以只问公开给调用方的描述符。固定上述档位，遍历一至八条等长请求，四条是第一个出现差异的规模，五条也能触发。九行精确命中可排除过度补齐。再保持十二行总量，撤销等长保证，要求仍能取得分段图。一个只会「强行选整图」的补丁会败在最后一项。

在[读者工程](../../../../../examples/labs/index.md#vllm)运行 `python3 regression/read.py 31`。程序用两列容量独立推算，再核对[三版分派记录](../../../../../examples/vllm/results/regression/dispatch.json)。前两个版本运行了对应提交中的建表与选择函数，配置限于这里讨论的单一查询长度、不用 LoRA。第三版调用[固定版测试中的管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/v1/cudagraph/test_cudagraph_manager.py#L1103-L1151)。这组实验不加载权重，也没有启动 GPU 重放。

下一步在已经能找到候选的版本上[改变一次执行决策](./policy.md)。这次故意舍弃一张合法的图，因而还要回答先前的测试没有涉及的问题。
