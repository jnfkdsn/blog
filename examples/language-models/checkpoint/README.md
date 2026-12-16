# GQA、Qwen 配置和真实权重对照

配合第 16–18 章。可直接读 [分组](./results/groups.txt)、[合并](./results/merge.txt)、[配置](./results/blueprint.txt)、[逐层对照](./results/parity.txt) 和 [续写](./results/continuation.txt) 的实际输出。源码位于 [blog 仓库](https://github.com/jnfkdsn/blog/tree/main/examples/language-models/checkpoint)，请保留文件的相对位置。

## 只用 CPU 的两个小实验

本次为 Python 3.12.4、PyTorch 2.7.1+cpu、NumPy 1.26.4，单线程。建议在独立环境中运行。以下命令从 blog 仓库根目录开始。

```bash
cd examples/language-models/checkpoint
python groups.py
python merge.py
```

- [groups.py](./groups.py) 用两个标量查询和一份共享历史，接着检查多种头数、查询分组与显式展开的结果和导数。开头的例子还分别对两个查询求导，检查它们怎样累加到共享投影。张量底层字节数依赖具体实现，不是硬件流量。
- [merge.py](./merge.py) 读取第 9 章 [decoder.py](../transformer/decoder.py) 和 [state.json](../transformer/results/state.json)。先直接合并，再重新创建优化器，继续 60 步。所有题都属于训练集。另从原始权重出发，同时翻转一组值投影的行和输出投影的列，再检查两份等价模型各自取均值后的答题差异。

## 只用配置

后三个实验使用 Transformers 4.49.0 的 Qwen2 eager 路径。参考环境额外使用以下版本。

```bash
python -m pip install transformers==4.49.0 tokenizers==0.21.4 huggingface_hub==0.30.2 safetensors==0.5.3
MODEL="$HOME/models/qwen25-05b-base-060db64"
```

只想运行 [blueprint.py](./blueprint.py) 时，在上述目录中放入 [config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json) 即可。用 meta 设备核对形状，在 CPU 核对旋转频率，窗口函数只创建一行掩码。

```bash
python blueprint.py "$MODEL"
```

## 在本地复核真实权重

以下下载约 1 GB。使用 [Qwen2.5-0.5B 基座版本](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，请给模型单独的空目录，避免与已有文件混用。如果已经备好相同文件，省略带 `--download` 的命令。前面的配置实验也能使用这里的目录。权重不随教材分发。

```bash
python common.py "$MODEL" --download
python common.py "$MODEL"
python parity.py "$MODEL"
python continuation.py "$MODEL"
```

[common.py](./common.py) 列出版本和七份文件的 SHA-256。只有显式要求下载才发起网络请求。加载使用本地配置、快速分词器和 safetensors。CPU 计算使用 FP32，两份实现和临时张量需要数 GB 可用内存。设置和命令适用于本次版本。注意力窗口的提示来自库构造函数，具体边界见配置实验。

- [reader.py](./reader.py) 直接从 safetensors 读参数，用 PyTorch 的基本运算实现这一种模型。只支持短的无填充单序列、连续位置、普通 RoPE 和本章的投影约定。
- [parity.py](./parity.py) 检查文件、全部独立参数、层内七个比较点、末端归一化、所有新增行的词表分数及各层完整 KV。`q0`、`k0` 表示旋转前，`q`、`k` 为旋转后。`4+2` 等行名是旧长度与新增长度，最后一条路线也会经过相同的边界。单次比较用绝对容差 0.001、相对容差 0.00001，同时记录最大绝对差。四个局部错误只在独立实现的第一层启用。另一次对照把独立实现全部层的旋转基数改为 10,000，固定其余条件，取第一层位置 1、查询头 7 的两项缩放点积。正确基数下还同参考网络实际输出的这一行注意力概率核对。
- [continuation.py](./continuation.py) 交换两行词表后恢复，重做分词与前缀复用，再分别计分、贪心和抽样。四次贪心调用都记录实际传进的 token、位置、缓存长度和输出行数。按每次返回时的 24 层 KV 快照及词表分数与独立实现核对。另试一次只保留三格提示缓存，重算末行。随机试验只抽一次，分布由全部处理后的分数验证。浮点误差、并列顺序和抽样结果可能随环境变化。
