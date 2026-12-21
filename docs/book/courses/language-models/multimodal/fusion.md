---
updated: 2026-12-21
description: 对照 DeepSeek-V4.1-Flash 和 Gemma 4 12B Unified 的两种 3×3 合并，沿像素依赖和图像区间推导主干实际收到的内容。
keywords: 视觉编码器、ViT、视觉语言模型、Gemma 4 Unified、DeepSeek-V4.1、图像投影、视觉特征合并
pageClass: compact-tables
---

# 视觉编码器与直接投影，图像块在哪里交换信息

一张文档左上角有表头，右下角有金额。把右下角的 9 改成 8，左上角送进语言模型的第一个向量会变吗？

先把图像尺寸、归一化和排列都固定，改动发生在预处理后的像素张量上。这样可以排除整张图片重新缩放、裁剪或调整对比度的影响。我们关心结构上有没有一条通路，至于某套参数能否读懂金额，得另做检验。

DeepSeek-V4.1-Flash 和 Gemma 4 12B Unified 在准备图像输入时都有一次 $3\times3$ 合并。两份实现的关键差异就藏在合并之前。

## DeepSeek 先在整张图上计算视觉特征

[DeepSeek 的视觉网络](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L37-L104)把每个 $14\times14$ 的 RGB 块展平，588 个数投影为一个向量。到这一步，左上角只见过本地像素。接下来的视觉 Transformer（ViT）为每个块计算查询、键和值，用二维旋转编码区分空间位置，同一张图内做双向注意力。

把左上角记为 $a$，右下角记为 $b$。省去多头与输出投影，一个头从左上角读到的结果是 $o_a=\sum_j p_{aj}v_j$。其中每个权重都要和整张图的打分一起算，

$$
p_{aj}=\frac{\exp(q_a^\top k_j/\sqrt d)}
{\sum_m\exp(q_a^\top k_m/\sqrt d)}.
$$

只改 $b$，会有两条通路。$v_b$ 改变带回来的内容，$k_b$ 改变读它的权重，连其他块的归一化分母也受到影响。即使 $a$ 和 $b$ 从来没有落入同一个合并窗口，**第一层注意力已经允许两者发生联系**。后面即使语言主干只沿序列向前读，排在前面的视觉向量也可能携带整张图的信息。

经过[配置中的 32 层](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json)，每个块仍有 1,024 维。合并器把特征还原成空间网格，在右边和下边补零至 3 的倍数，取互不重叠的 $3\times3$ 窗口。每个窗口的 $9\times1024$ 个数经两层投影，输出一行语言主干所需的特征。因此主干接收的图像向量少了，前面 32 层的注意力仍要按原有块数计算。

实际读权重时，还得知道投影矩阵每一列乘的是哪一个分量。把每块缩成两维，九块依次写成 $(0,1),(2,3),\ldots,(16,17)$。[这里的合并器](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py#L114-L119)先取九块的第一个分量，再取第二个。投影层实际看到的是九个偶数，接着九个奇数。若像上一节那样每个块的分量相邻地放，行宽正确，原来的投影权重却会乘到别的位置。

## Gemma 先把像素重排为更大的块

换成 [Gemma 4 12B Unified](https://gemma.ai/tutorials/visual-guides/gemma-4-12b/)。只读[配置](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/config.json)，可以同时看到 `patch_size=16`、`pooling_kernel_size=3` 和 `model_patch_size=48`。若这里做平均池化，九个小块同一位置的九个红色分量就会合成一个数。数一遍输入和输出就能发现问题。

取已经准备好的 $96\times144$ 张量。小块网格是 $6\times9$，合并后是 $2\times3$。

| 表示 | 行数 | 每行分量 | 总数 |
|---|---:|---:|---:|
| $16\times16$ 个 RGB 像素 | 54 | 768 | 41,472 |
| $48\times48$ 个 RGB 像素 | 6 | 6,912 | 41,472 |

数量相同还不能证明取值相同。给每一个分量编上号，按[原函数](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/gemma4_unified/image_processing_gemma4_unified.py#L139-L210)重排，再和直接切出六个 $48\times48$ 区域的结果比较，两份张量逐项一致。合并时得把左上小块的第一行像素和右邻两块的第一行接到一起，然后才轮到第二行。如果把九个小块各自展平再首尾相接，总数相同，位置却会错。[位置编号实验](../../../../../examples/language-models/multimodal/grids.py)可以逐项检查这两种次序。

接着，[视觉输入模块](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py#L775-L834)对一个大块单独归一化、投影，加上横纵两个位置向量，再投到主干。两个大块没有互相读取的地方。此时改动右下角，左上角的输入向量保持原值。要接触另一个区域的内容，需要进入主干。这个版本给连续视觉区间分配组号，允许同组视觉位置双向读取，普通文本仍需遵守因果条件。

所以，**取消独立视觉编码器以后，模型仍然要学习怎样解释像素**。可训练的输入投影、位置向量和主干共同承担了这件事。如果比较两套结构的代价，至少要知道各层处理多少行、行宽是多少、允许哪些位置互相读取。仅凭两边都有一个 3，推不出相同的代价和效果。

## 280 个图像向量为什么会占 302 行

回到 DeepSeek。语言主干需要恢复二维的行边界。[图像处理器](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py#L101-L138)在每行特征后另放一个换行位置，包括最后一行。整幅图前后还有起止符。若合并后是 $h\times w$，主干区间长为 $h(w+1)+2$。

| 输入高×宽 | 编码器网格 | 合并后 | 主干区间 |
|---|---|---|---|
| 560×840 | 40×60 | 14×20 | 280＋14＋2＝296 |
| 840×560 | 60×40 | 20×14 | 280＋20＋2＝302 |

第一张图的最后一个窗口在纵向只剩一排有效向量，另外两排补零。转置以后仍有 280 个内容向量，换行多了 6 次。再试一次，只把一张高 504、宽 672 的图片加宽一个像素。原来 48 列块恰好分成 16 组。现在需要第 49 列，12 排各增加一组，主干区间从 206 行变成 218 行。[把尺寸代入程序](../../../../../examples/language-models/multimodal/grids.py)可以检查这两个边界。遇到超大或极小的图，先按处理器的像素与位置预算取得实际尺寸。

[输入替换](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1231-L1270)还有一个容易漏掉的细节。区间里所有位置都用同一个编号，程序另外记录类型，把内容位置替换成图像特征，给起止和换行写入各自学到的向量。整个区间也参与模态判断。读过[专家路由](../experts/router.md)的读者可以继续查[这里的偏置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L811-L829)。选择专家时使用视觉偏置，取混合权重时回到原分数。图像位置也被排除在 Engram 的文本 n-gram 计算之外。

最后换一种架构。若图片留在独立的记忆中，只让文字通过[交叉注意力](../transformer/cross.md)来读，图片变宽增加的首先是源侧键值数量，文字自注意力中的位置可以不变。分析一个陌生模型时，先找到图像特征作为谁的输入，才能判断它的长度应该计入哪个序列。
