---
description: 推导两个词元的条件概率，验证打分头的权重、模板末行和实际返回值。
keywords: vLLM、Qwen3 Reranker、打分、条件概率、分类头
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import RankHead from './RankHead.vue'
</script>

# 把 yes 和 no 的词表投影化成一个打分头

重排模型被要求只回答 yes 或 no。按照生成模型的写法，可以计算整个词表的分数，取出这两个编号，再在它们之间比较。要给一百万个候选配对打分，反复生成其余十几万项就显得浪费了。这里有一次可以在装载时完成的化简。

## 只在两个答案之间归一化

用 $h$ 表示模板最后一行的隐藏状态，$y,n$ 分别表示 yes、no 的 logits。将可选答案限定为这两个词元，记此时回答 yes 的条件概率为 $p_{\text{yes}}$。

$$
\begin{aligned}
p_{\text{yes}}
&=\frac{e^y}{e^y+e^n}\\
&=\frac{1}{1+e^{-(y-n)}}.
\end{aligned}
$$

若词表投影没有偏置，$y-n=(w_y-w_n)^\top h$。在装载时先减两行，每一对文本就只需要一次向量内积和一次 sigmoid。若原投影有偏置，差值还要加上 $b_y-b_n$。若答案本身要生成多个词元，后续分数又取决于已生成的内容，这个单行变换就不够了。

[固定版本的适配代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/adapters.py#L565)临时恢复输出头，按配置 `classifier_from_token=["no","yes"]` 查出两个编号。它取第二行减第一行，转换到 FP32 后相减，将结果装入 `score.weight`，随后删除临时输出头。这里词表权重和输入嵌入共享。[实测](../../../../../examples/vllm/results/extensions/score.json)从嵌入矩阵另取第 9693 行减第 2152 行，与分类权重的最大绝对差为零。

## 打分的输入止于哪里

[原模型说明](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)和[本次模板](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/examples/pooling/score/template/qwen3_reranker.jinja)约定了指令、问题和文档的顺序。文档之后还有助手开头和空的思考段。输入以换行编号 198 结束。此时模型正要回答，末行才对应我们想比较的两个词。把文档最后一个句号当成末行，等于改变了问题。

<RankHead />

北京文档的两个分数分别为 20.7228 和 15.5001。虽然 no 的分数也很大，决定结果的是它们相差 5.2227。编译器文档相差约 −11.6020。在第二轮里它只处理了 43 行，若提前使用当时的 0.3229，会把最终约 0.00000915 的结果抬高许多。

## 这个分数不能回答什么

若要得到 yes 在完整词表里的概率，还需要知道其他词元分走的概率质量。设第三个词元的 logit 比 yes 大 10，二选一的分数丝毫不变，完整词表内 yes 的概率却已经小于 $e^{-10}$。因此 0.9946 既不保证自由生成会输出 yes，也不能直接解读成检索正确率为 99.46%。

文档向量可以离线存入索引。这一行分类权重也可以离线准备。**需要与每个问题重新计算的，是联合输入产生的隐藏状态。** 把输出头缩到一行没有消除这部分代价。
