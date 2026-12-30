---
description: 分别对照独立实现和同一执行器，找出哪个投影先偏离了参照。
keywords: vLLM、装载验证、残差、逐层误差、Transformers
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import LayerCheck from './LayerCheck.vue'
</script>

# 用逐层对照定位漏装和等形状错装

一份权重漏掉了第一层的 K。另一份保留了 K 和 V 的名字，交换了两者的内容。哪一份更难排查？

第一份[在启动时被拒绝](../../../../../examples/vllm/results/extensions/missing.json)。报错精确到了 `model.layers.0.self_attn.qkv_proj.weight.k`。虽然 Q、V 已经写过这个融合参数，[默认装载器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/model_loader/default_loader.py#L565)仍能发现缺失的分片。第二份能启动，有 226 个具名参数，第一次生成也返回了合法编号 220。

## 给正确实现准备两条参照

用同样的 [11 个词元编号](../../../../../examples/vllm/results/extensions/hf.json)，关闭采样随机性，观察最后一个位置预测的下一项。模型在评估模式，批里只有这一条请求。保留同一输入所有位置的中间量。

**独立计算参照**来自 CPU 上 Transformers 的 Qwen3，使用 BF16 权重和 eager 注意力。它不经过这里的 vLLM 模型类、融合层和装载器，能帮助识别两条 vLLM 路径共有的错误。不同的运算顺序和舍入会留下差异。

**布局变换的参照**来自同一张 GPU 上的原生 vLLM。在相同设置下只换装载方法，算子和输入都应保持不变。这里还可以直接拆开设备上的融合权重，与转换前文件里的 Q、K、V 逐元素对照。28 层共 84 个切片，无损的格式转换没有理由改掉其中任何一个值。

## 先确认两边比较的是同一个数学量

[解码层](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/qwen3.py#L283)返回一对张量。经过注意力残差相加之后，前馈层算出增量 $u$，已有残差 $r$ 单独向后传。下一次归一化会把相加一起做。Transformers 层出口已经给出 $r+u$。如果只挂钩元组的第一项，就会把整条残差路径当成装载误差。

[采集程序](../../../../../examples/vllm/extensions/port.py)因此先做 `out[0] + out[1]`，再记录该层输出。首层还在头归一化和旋转位置编码之前拆出三段投影。末端记录最终归一化输出以及末行 logits。总计 $3+28+1+1=33$ 处。

用 $e=\lVert y-r\rVert_2/\lVert r\rVert_2$ 衡量整张张量相对参照的偏差。下表给出本次测量的部分结果。

| 观察处 | 原生对 CPU | 新布局对原生 | 交换 K、V 对原生 |
|---|---:|---:|---:|
| Q 投影 | 0.00267 | 0 | 0 |
| K 投影 | 0.00243 | 0 | 1.056 |
| V 投影 | 0.00357 | 0 | 2.997 |
| 第 0 层出口 | 0.01175 | 0 | 2.172 |
| 第 27 层出口 | 0.01070 | 0 | 0.967 |
| 末行 logits | 0.01560 | 0 | 1.310 |

<LayerCheck />

[原生](../../../../../examples/vllm/results/extensions/native.json)和[新布局](../../../../../examples/vllm/results/extensions/packed.json)的 33 处完全相等，首选都是 6588。[交换组](../../../../../examples/vllm/results/extensions/wrong.json)只有第一层两段权重不符。Q 投影还相等，K、V 投影就已经偏离。到这里不必再从采样器、KV 页表或位置编码查起。若三段投影都对、缓存中的 K 却不对，检查范围才应向旋转、写址和读回移动。

0.01560 只是这一输入、这对实现的一次观测。换一层、换一种精度甚至只换批形状，都不能直接拿它当合格线。这里能做更强判断的原因，是手中还有一个**只改变存储布局**的对照。
