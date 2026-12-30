---
description: 跟随三条不等长请求，从请求槽推到适配器编号、设备权重槽和输出行。
keywords: vLLM、LoRA 混批、LoraState、Punica、行映射
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import AdapterRows from './AdapterRows.vue'
</script>

# 混批时每一行怎样选中自己的适配器

一次提交三条输入，依次长 33、7、17 行。第一条使用适配器 11，第二条用基础模型，第三条使用适配器 22。把这个列表直接交给层计算，会遇到两个问题。执行端本轮采用的是 7、17、33 的次序，真正放权重的地方则只有两个槽。

## 请求槽与权重槽各自保存什么

在[即时执行记录](../../../../../examples/vllm/results/extensions/lora.json)中找到 `length`。本轮输入的三条请求分别来自请求状态槽 1、2、3。[LoraState](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/lora_utils.py#L85)在请求加入时，就把各自的适配器整数编号写在请求槽旁边，没有适配器的请求写 0。用本轮 `idx_mapping` 查这些槽，依次得到 0、22、11。

另一张表 `lora_index_to_id` 此时为 `[22,11]`。它说明设备权重槽 0 装着适配器 22，槽 1 装着 11。读表要反过来找，基础模型用 −1 表示跳过增量。**请求中的 0 表示不使用适配器，层计算中的槽 0 却确实装了权重。**

<AdapterRows />

## 两种行数，不能只做一张映射

[执行端](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2044)传给 `make_lora_inputs` 的行数有两份。本例中，主干投影要对每个新词元工作，得到的映射按 7、17、33 次展开。计算增量时，前 7 行跳过，第 7 至 23 行使用槽 0，第 24 至 56 行使用槽 1。

输出投影只处理这三条请求各自的最后一行。这次的 `prompt_lora_mapping` 因此只有 `[0,22,11]` 三项。它描述的是需要算 logits 的行归属。虽然我们只给 Q 投影加了 LoRA，执行端仍构造了这张映射。若输出头也有适配器，它就需要这份信息。遇到[投机验证](../generation/verify.md)，一条请求还可能贡献多行待验证分数，不能写死“一条一项”。

在[装入活动适配器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/lora_model_runner_mixin.py#L42)后，[映射转换](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/lora/punica_wrapper/utils.py#L91)才能按当前权重槽表把编号翻译成位置。把“适配器 22 在槽 0”长期存在请求里，一旦发生替换就会读到另一位用户的增量。

## 下一轮会重新排列

同一次运行的第二步，每条请求只新增一行。请求槽次序变为 3、1、2，适配器编号变为 11、0、22。此时上一轮输出头映射的长度恰好也是 3，沿用它不会越界，却会把三行全部配错。

为排除这种错误，[程序](../../../../../examples/vllm/extensions/adapters.py)把 7 行和 17 行的输入也分别独算，再按输入和适配器配对。三条请求的两个生成编号都与独算相符。第一步的完整 logits 相对误差最大约 0.0123。还可以逐行对照首层的低秩计算。只检查生成编号仍有盲点，上一节已经看到，两个不同适配器可能连续给出同样的首选。
