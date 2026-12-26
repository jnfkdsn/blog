# 从模型配置到客户端交付

从[读者工程](../README.md)的 `examples/inference-systems` 目录运行。第一部分只用 Python 3.11 或 3.12 标准库。新采集需要模型，按所选实验准备即可。

## 第 50 章　先留一份独立预测

`python3 transfer/forecast.py` 只显示[配置](./case.json)，甲为 `alpha`，乙为 `beta`。两个模型都处理八条独立请求，每条新增一行。甲的全部层都做全注意力，投影八行，比较历史 256 和 4096。乙仅 `full_zero_based` 所列的层做全注意力，其余层每通道留三格卷积状态。两种前馈都含门、值、输出三个矩阵。

如果还没有读过实测结果，可以试着只用这些数字回答以下问题。在 8 GiB 卡上划出 7 GiB 给甲的参数和 KV，只保留 4097 个位置或保证全部写满 8192 个位置时，各能接多少条长请求？换长历史后解码要多花多久？八个专家槽位够不够本轮使用？先保留自己的假设和能推翻它的观测。若想用短历史计时作参照，再运行 `python3 transfer/forecast.py --short`。写完预测以后再打开下列记录。

```sh
python3 transfer/forecast.py --reveal
python3 transfer/experts.py
```

第一条先算即时容量、存在完成顺序和同时长满三种限制，再从[实测样本](../results/transfer/dense.json)重算每轮中位数，另读 [CPU 对照](../results/transfer/reference.json)和[逐层对照](../results/transfer/isolate.json)。检查两次长短批预测，再比较同样的总历史分成几组。预报偏差按实测作分母，等时比较按较小值作分母。[参考输出](../results/transfer/forecast.txt)

第二条从[路由分数](../results/transfer/router.json)重建每行的选择。可以自行换一个初始驻留集合，或限制处理分派的先后顺序，再比较[按专家处理的传输下界](../results/transfer/experts.txt)。该实验只执行一层的路由计算。

## 第 51 章　分别改变交付对象

```sh
python3 transfer/embedding.py
python3 transfer/vision.py
python3 transfer/denoise.py
python3 transfer/delivery.py
```

- [文档检索](../results/transfer/embedding.txt)读取[原始向量](../results/transfer/embed.json)。比较填充前后每份向量、四项相似度和排名，查询始终单独编码。可以试试换一条查询，看它对同一批向量误差有多敏感。
- [视觉前缀](../results/transfer/vision.txt)核算[各路径计时与状态大小](../results/transfer/vision.json)和[后继坐标](../results/transfer/coordinates.json)。所有图像都由数值张量构造。错误命中改特征，错误坐标实验保留正确特征。
- [标量去噪](../results/transfer/denoise.txt)同时用逐步更新和余弦乘积计算最终分布。可以给 `evaluate` 传入另一组从半个圆周率降到 0 的角度。这是可解的数学模型，无须图像权重。
- [客户端交付](../results/transfer/delivery.txt)在构造的事件记录上比较截止时间。先改变 V 的期限，再决定 B 的两份向量何时才能使用。这里的时钟与设备计时无关。

## 可选实验　重新取得自己的观测

参考环境为 Linux x86_64，Python 3.12，PyTorch 2.9.0+cu126，Transformers 5.8.1，RTX 4060 Laptop GPU 8 GiB。两个 SmolLM2 对照分别使用 CPU FP32 与 CUDA BF16。视觉实验用 PyTorch 的 Gated DeltaNet 回退路径，未安装可选加速库。BGE 使用 CPU FP32。单层路由只需 CPU PyTorch，存档使用 2.7.1+cpu 与双精度运算。

若需独立环境，可在新虚拟环境内安装。仅运行 CPU 对照时，第一条换成 `python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu`。以下各节在同一终端中运行，需要访问模型仓库的步骤只有下载。模型遵循各自的上游许可，权重不在实验包内。

```sh
python -m pip install torch==2.9.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==5.8.1 tokenizers==0.22.2 huggingface_hub==1.14.0 safetensors==0.7.0 pillow numpy
RUN=$(mktemp -d)
echo "$RUN"
```

采集程序校验固定版本的权重，只写新文件。若权重已在本地，把各命令的模型目录换成自己的目录。`TRANSFER_RUN` 只影响对应一条复算命令的数据来源，不修改随包记录。

### SmolLM2 的原生对照、单步计时和拆组实验

[SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) 的分词器不参与这个实验。输入按请求号和位置确定。`reference.py` 可独立在 CPU 上运行。后两条采集需要支持 BF16、Flash SDPA 和 CUDA Graph 的设备。先完成正确性检查，显存不足可以只用随包记录。

```sh
hf download HuggingFaceTB/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 config.json model.safetensors --local-dir "$RUN/smol"
python transfer/reference.py "$RUN/smol" "$RUN/reference.json"
python transfer/capture_dense.py "$RUN/smol" "$RUN/dense.json"
python transfer/isolate.py "$RUN/smol" "$RUN/isolate.json"
TRANSFER_RUN="$RUN" python transfer/forecast.py --reveal
```

[同一执行器](../engine/qwen3.py)在每次计时前准备好组和位置，固定历史并覆盖末行。两轮逆序，各形状测 15 对。同一组的逐个提交与图重放要逐元素一致。改变分组后比较总变差与最高分编号，不要求出现与参考机相同的差异。CPU 原生对照和设备原生对照只查两条 129 行的序列。

### LFM2 的第一层路由器

只需要[首个权重分片](https://huggingface.co/LiquidAI/LFM2-8B-A1B/tree/7ed1404fdf502a5446c1b67d4fe1533158d6f2ad)。已有该文件时可以直接传目录。只想取所用的两个张量，可在支持字节范围下载的环境中执行以下命令。范围指向这个版本分片内的绝对字节位置，两端都包含。程序另行检查长度和摘要。

```sh
mkdir -p "$RUN/moe"
URL=https://huggingface.co/LiquidAI/LFM2-8B-A1B/resolve/7ed1404fdf502a5446c1b67d4fe1533158d6f2ad/model-00001-of-00004.safetensors
curl -fLsS --range 1216471352-1216602423 --max-filesize 131072 "$URL" -o "$RUN/moe/gate.weight"
curl -fLsS --range 81336-81463 --max-filesize 128 "$URL" -o "$RUN/moe/expert_bias"
python transfer/capture_router.py "$RUN/moe" "$RUN/router.json"
TRANSFER_RUN="$RUN" python transfer/experts.py
```

### 文档嵌入与图文问答

[BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 在 CPU 上运行。`capture_embed.py` 中保留四段原文和带检索指令的问题。

```sh
hf download BAAI/bge-small-zh-v1.5 --revision 7999e1d3359715c523056ef9478215996d62a620 config.json tokenizer.json model.safetensors --local-dir "$RUN/embed"
python transfer/capture_embed.py "$RUN/embed" "$RUN/embed.json"
TRANSFER_RUN="$RUN" python transfer/embedding.py
```

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 可直接复用模型课图文实验的文件。两次采集都用 GPU。第一条有预热和九次同步计时，可能需要数分钟。第二条只做正确性与坐标干预。比较前复制递归与卷积等全部状态，避免原地更新覆盖参照。它们使用相同预处理和提示，计时不含图片上传、预处理、排队和客户端交付。

```sh
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 config.json model.safetensors.index.json tokenizer.json model.safetensors-00001-of-00001.safetensors --local-dir "$RUN/qwen"
python transfer/capture_vision.py "$RUN/qwen" "$RUN/vision.json"
python transfer/capture_vision.py "$RUN/qwen" "$RUN/coordinates.json" --coordinates
TRANSFER_RUN="$RUN" python transfer/vision.py
```
