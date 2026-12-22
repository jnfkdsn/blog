# 长上下文、稀疏注意力与历史压缩

第 19–23 章的程序。保留整个[语言模型目录](https://github.com/jnfkdsn/blog/tree/main/examples/language-models)的相对位置，第 19 章会读取同一门课第 9 章的模型。可先读各项输出，不必下载外部权重。

## 六个离线实验

从实验包或 blog 仓库根目录运行。本次使用 Python 3.12.4 和 PyTorch 2.7.1+cpu。若环境没有 PyTorch，可在独立环境中使用 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`。最后一项只用 Python 标准库。

```bash
cd examples/language-models/history
python window.py
python information.py
python mla.py
python indexer.py
python compress.py
python sources.py
```

- [窗口与插值](./window.py)读取[两层解码器](../transformer/decoder.py)和[原权重](../transformer/results/state.json)。[结果](./results/window.txt)给出第一条记录改色后首选答案改变和两题都答对的数量、三种提问位置各自的命中数、第一条记录改色后的最大分数差、短序列位置缩放、干扰项和长序列对照。询问第一条的 162 道题按第二条相对第一条的颜色偏移分为三组。shift 为 0、1、2 表示沿红、蓝、绿循环后移的步数，每种 54 道。末尾单列其中三道只改变第二条颜色的题。
- [条件熵和预测损失](./information.py)复用 `window.py` 与第 9 章权重。按末行能接触的原始输入分组，核对五组窗口的[平均损失、下界和 KL 散度](./results/information.txt)。
- [MLA 等式](./mla.py)用随机投影检查分数、概率、读出和导数，随后故意改错一次分母。比较[误差量级](./results/mla.txt)。
- [索引器](./indexer.py)给出一行人工索引分数和两个主注意力头。对比[稠密和稀疏集合内的梯度](./results/indexer.txt)。可以把最后一个值坐标从 1 改成 0，观察输出误差与排序误差的关系。
- [分组压缩](./compress.py)以合成的投影和打分为输入，检查[逐次追加和两种错误](./results/compress.txt)。HCA 另用每通道三个标量进行在线汇聚。范围截止于逐通道汇聚，随后另按配置计算条目数。没有运行位置旋转、量化或整个注意力层。
- [跨层来源](./sources.py)在单个查询上模拟[两级选择](./results/sources.txt)。主干层号、压缩倍率、块宽和预算取自正文链接的固定版本。分数是人为指定的，排名次序只用于解释入选集合，不模拟内核对下标的重排。

## 选做 DeepSeek-V2-Lite 首层复算

[程序](./lite.py)和[预先记录的结果](./results/lite.txt)对应 [DeepSeek-V2-Lite 的指定版本](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/tree/604d5664dddd88a0433dbae533b7fe9472482de0)。编号人为选在前 16 行之内。只读嵌入表前 16 行、第一层的输入归一化与注意力参数。模型权重不在实验包中。请按上游模型许可使用。

在上面的 history 目录中，若已有同一版本的第一个分片，可直接指定本地文件。

```bash
python lite.py --shard /path/to/model-00001-of-000004.safetensors
```

若可以访问 Hugging Face 且网络支持 HTTP Range，也可以只取三个区间，共约 26.32 MiB。程序校验每个区间的长度和 SHA-256。请将缓存留在实验目录之外。

```bash
python lite.py --dir "$HOME/.cache/lm-v2-lite" --fetch
python lite.py --dir "$HOME/.cache/lm-v2-lite"
```

网络返回整片时程序会停止，改用本地分片即可。两种方式都只按字节读取权重，不执行仓库中的模型代码。检查点是 BF16，运算使用 CPU 双精度。脚本按相邻坐标对旋转，参考实现先把两半重排后旋转，两者在共同排列下的点积一致。

程序将固定八行的投影提前算好，再按每段可用的前缀读取。检查的是注意力的分块语义，未测量真实 KV 分配、整模推理质量、速度或峰值内存。不同运行环境的浮点末位可能不同。
