# 混合专家与条件记忆实验

《Transformer 与现代语言模型》第 30–33 章。下载语言模型实验包后，从解压出的 `language-models` 目录进入 `examples/language-models/experts`。在 blog 仓库根目录也使用同一路径。实验只用 CPU。程序输出随包保存在 `results`，可以先读记录。

## 本地推导和训练

实测 Python 3.12.4、PyTorch 2.7.1+cpu。推荐独立虚拟环境，已有 PyTorch 时可先直接运行。

```bash
cd examples/language-models/experts
python -m venv /tmp/lm-experts
source /tmp/lm-experts/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python routing.py
python capacity.py
python balance.py
python scores.py
python specialization.py
python engram.py
python credit.py
python latent.py
```

| 程序与预存输出 | 可以修改的地方 |
|---|---|
| [路由与梯度](./routing.py) · [记录](./results/routing.txt) | 在 `check` 中核对两套分母。`train` 中固定两个专家的输出，观察错选时有没有改变路由的训练信号。换专家输出时，末尾针对原始输入的断言可能不再成立。 |
| [专家重排](./capacity.py) · [记录](./results/capacity.txt) | 改 `factor`、行的到达次序和第三选择，比较溢出前后的原行结果。转发只处理本例中还有可用候选的情形。 |
| [均衡反馈](./balance.py) · [记录](./results/balance.txt) | 先分开计算两条序列的辅助损失，再合起来算。`control` 中的选择偏置在每步结束后更新。 |
| [路由打分](./scores.py) · [记录](./results/scores.txt) | 先同时平移三个 logits，再加入选择偏置。比较两位胜者的权重与分数梯度。 |
| [专家与路由器联合训练](./specialization.py) · [记录](./results/specialization.txt) | 四行按 A 到 D 排列。分别冻结两个部件，换初始路由，再给损失添加均衡项。记录的步数指已完成几次更新。 |
| [条件记忆](./engram.py) · [记录](./results/engram.txt) | 小词表使用已分开的完整单词和人工指定的压缩编号。把门控前的有符号平方根开关切换一次，再清空短卷积历史。表项、投影和查询是构造的输入，用于对照两种公式。 |
| [表项与门的梯度](./credit.py) · [记录](./results/credit.txt) | 只对第 12 行计算两词交叉熵。比较位置 9 上的两条回传路径，再核对第 20 行参数的梯度能否由两次使用相加得到。 |
| [缩维预算](./latent.py) · [记录](./results/latent.txt) | 分别固定、增加入选数。构造被同一个投影压成相同向量的两个输入，核对全宽路由器和输出空间的约束。 |

## 可选的真实权重复算

可以单独选择一个模型。材料只含字节范围、形状、输入编号和结果，不分发权重。下载前请查看对应的模型许可。只取已固定版本中需要的区间，使用支持 HTTPS 与范围请求的 curl 7.71 或更新版本。每个区间完成后单独检查长度和 SHA-256，成功的区间可以复用。网络代理若不支持 Range，可改用下方的本地模式。

| 代号 | 模型与清单 | 缓存字节数 | 实际计算范围 |
|---|---|---:|---|
| q | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) · [40 段](./q.json) | 125,153,664 | 第 0 层 Gated DeltaNet、路由、末行的八位专家与共享门 |
| n | [Nemotron 3 Super BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/tree/2dc98e2afe4face0e4ce40972a915c45368bd34a) · [72 段](./n.json) | 592,648,960 | 第 0 层 Mamba-2、第 1 层路由、两条末行共用和独有的 24 位专家及共享分支 |

```bash
CACHE="$HOME/.cache/lm-experts"
python weights.py q "$CACHE"
python hybrid.py q "$CACHE"
python positions.py q "$CACHE"
python intervene.py q "$CACHE"

python weights.py n "$CACHE"
python hybrid.py n "$CACHE"
python positions.py n "$CACHE"
python intervene.py n "$CACHE"
```

只有 [weights.py](./weights.py) 的准备命令可能联网。已有同一版本的原始分片时，可用 `python weights.py n "$CACHE" --local /path/to/nemotron` 代替对应下载命令。路径指向清单中前两个原始 safetensors 分片所在的目录。`offset` 从文件开头按字节计，已包含头部。[读取程序](./weights.py)不执行远端代码。权重按需从 BF16 或 FP32 转为 FP32，建议为较大的复算留出数 GB 主存。

两条提示为 `The capital of France is the city of` 和 `The capital of Japan is the city of`，无聊天模板，无额外起止标记。编号用各仓库的 `tokenizer.json` 核过，均为八项。清单只覆盖这些词嵌入行和两句末行入选的专家，不能随意换提示。若更换输入或数值实现后出现缺失的专家编号，应先核对分词、路由边界和精度，不要用另一位替代。

1. [mixers.py](./mixers.py) 从零状态逐项读完整段。Qwen 用每头 128 × 128 的纠错矩阵。Nemotron 按发布代码的 PyTorch 路径计算步长和直通项，组内先乘门再做 RMSNorm。
2. [hybrid.py](./hybrid.py) 计算各行选择，只有末行实际进入前馈层。查看 [Qwen](./results/q.txt) 和 [Nemotron](./results/n.txt) 中的 `raw_score`、`priority` 和 `weight`。`margin` 为最后入选者和首位落选者的优先级之差。`round_input_only` 保留八行形状，只把打分输入舍入到 BF16 后回到 FP32 计算，权重本身已按 BF16 保存。
3. [positions.py](./positions.py) 对齐两句的八个位置，再把 France 的位置 6 末态交给 Japan 的位置 7。结果中的 `state` 是各头全部状态之差的二范数，`common` 只统计交集，`of_within_F_J` 分别在两句内部比较位置 2 和 7。`paths_text_conv` 下每个标签的第一位给出词元序列，第二位指定短卷积和 SiLU 输出的来源。F 指 France，J 指 Japan。`JF` 只让 Japan 的逐位置投影继续参与，递推读取的局部卷积向量全部来自 France。比较末行的专家名单，另在 Nemotron 上计算末行路由分支的输出。网页使用同一份 [Qwen](./results/q-positions.json) 与 [Nemotron](./results/n-positions.json) 记录。
4. [intervene.py](./intervene.py) 用两份名单的并集做交叉计算。三元组依次表示专家输入、原分数、入选名单的来源，0 为 France，1 为 Japan。`max_single` 是变化量最大的单项。观察 [Qwen](./results/q-changes.txt) 与 [Nemotron](./results/n-changes.txt) 交换替换顺序后的数值。最后在 Nemotron 上只给专家 97 增加选择偏置。两次扰动围绕本次实测边界选取，其他数值环境中先看 `France boundary` 打印的间隔。

相同输入在不同 CPU 和数学库上可能有末位差异。这里检查的是模型内部的局部计算，不产生词表分布，不测 GPU 延迟、带宽或多卡通信。
