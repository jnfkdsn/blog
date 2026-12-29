---
description: 沿两条提示从 33 行有效输入走到 64 行主干和两行词表投影，定位模型编译的入口、出口与调用者。
keywords: vLLM、Qwen3、TorchDynamo、FX、模型主干、词表投影
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Backbone from './Backbone.vue'
</script>

# vLLM 编译的是哪一段模型前向

在[第 12 章](../runner/weights.md)，我们跟着一行输入算完了 Qwen3 的第一层。现在要让同一个模型每天处理很多批请求。批次的大小、词元和历史一直在换，但层与层之间的计算关系相当稳定。引擎可以提前把哪些工作做完，等请求到来时直接用？

这件事有两个层次。**编译**时，想把反复执行的张量计算变成能高效运行的程序。例如两次逐元素运算可能合并成一个内核。**CUDA Graph 捕获**时，程序已经能跑了，希望把一系列提交给 GPU 的工作记录下来，以后一次提交就能再次发起。要理解二者怎样配合，先确定它们各自能看到一次请求中的哪一段。

## 一次前向有三种行数

[本次运行](../../../../../examples/vllm/results/compile/cold.json)用 vLLM 0.36.0、Model Runner V2、Qwen3-1.7B、BF16 和单卡 FlashAttention。为便于追踪每一批，关闭[提前调度](../overlap/queue.md)，保留编译和设备图。两条请求 A、B 分别带 16、17 项提示。A 要生成两项，B 只要一项。

调度器给了 33 行。运行器本轮选择按 64 行执行主干。到输出头却只有两行，最后得到 `[2, 151936]` 的词表分数。三处分别数的是所需输入、实际使用的程序规格和需要预测的位置。

<Backbone />

A 在第 15 行结束提示，B 的最后一行是 $16+17-1=32$。运行器[按这两个下标取隐藏向量](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1798-L1822)，才进行词表投影。若在图里找一个 $64\times151936$ 的输出，从一开始就找错了对象。多出的 31 行可以让主干使用现有的图规格，却不能多出 31 个有效的写入位置，模型外只为 A、B 各取一行。

这里的“64 行”描述张量的外形。注意力能利用有效长度和行边界，内部每个内核实际做了多少工作还需要单独判断。

## 从外层模型找到被编译的模块

[Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L481-L500)有两个值得分开读的方法。省去可选输入后，调用关系如下。

```python
def forward(self, input_ids, positions):
    return self.model(input_ids, positions)

def compute_logits(self, hidden_states):
    return self.logits_processor(self.lm_head, hidden_states)
```

`self.model` 才是带有 [`@support_torch_compile`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L306-L317) 的 `Qwen3Model`。在本机单卡的[前向](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L375-L425)中，它查词嵌入，依次调用 28 个解码层，归一化后交回隐藏表示。外层拿到这份返回值就可以结束前向。什么时候选行、何时算分，仍由模型运行器安排。

如何从编译产物反过来证实这个判断？TorchDynamo 跟踪 Python 执行，把可以交给后端的计算表示为一张 FX 图。图的节点记录调用及其输入，`return` 给出这一段 Python 需要取回的结果。看[切分前的图节选](../../../../../examples/vllm/results/compile/backbone.txt)，开头能找到词嵌入和第一次联合投影。末尾的 `fused_add_rms_norm` 返回多个值，`getitem` 取出第一项，紧接着就是返回。输出还没乘词表矩阵。

权重名也容易误导。嵌入表本身已经有 151936 行。即便见到这样一个大矩阵，也要看它是按词元编号**读行**，还是与隐藏向量相乘为所有候选**算分**。

## 装饰器什么时候改变一次调用

这里有一个容易被简写掩盖的区别。外层调用 `self.model(...)`，Python 会先进入这个对象的 `__call__`。装饰器改变了这个入口。若自行在调试代码里改成 `self.model.forward(...)`，就可能跳过准备研究的那段逻辑。

[初始化时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L408-L445)，先构造真实的层与权重，再检查编译模式和模型条件。若交由上层统一调用原生 PyTorch 编译，当前模块不重复接管。这里使用 vLLM 自己的后端，包装器以原来的 `forward` 为跟踪对象建立编译入口。至此有了一个可以在调用时编译的函数，还没有本次输入对应的程序。

[实际调用时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L526-L550)，如果外层正在编译，就把前向留给它继续跟踪。已备好可复用的函数时，后续调用可以直接用它。本次首次构建则需要[跟踪、编译并执行一次](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L681-L718)。外层的取分沿[模型状态对象](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_states/interface.py#L272-L275)回到 `compute_logits`，没有重新进入这个主干入口。

## 新请求到来时已经有哪些东西

冷启动时，引擎会先用构造的输入运行模型，给编译器一次观察前向的机会。后端收到 FX 图，划分区间、变换计算并准备可调用的实现。随后运行器再为选定的规格捕获设备工作。真实请求进入时，既可以重放其中一段，也可以重放整段主干。下一批只有一行 A 时，仍需要在主干之外做词表投影和选词。

可以在[读者工程](../../../../../examples/labs/index.md#vllm)运行 `python3 compile/read.py 20`，把 `pair0` 和 `pair1` 连起来。两批使用同一个动态程序，却没有按相同的方式提交给 GPU。第 20–23 章先沿编译产物往下读，第 24–25 章再回到这两次真实调用。先要解释的是，[同一张图怎样同时接受 64 行和一行](./symbol.md)。
