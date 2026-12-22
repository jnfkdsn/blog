# 线性注意力、状态空间模型与混合架构

第 24–29 章的实验。从语言模型实验包或 blog 仓库根目录进入 `examples/language-models/recurrence`。每个程序的结果都在 [results](./results/) 中。第 24–28 章只用生成的输入和参数，读第 29 章也可以直接对照随包记录。

## 十个 CPU 实验

本次使用 Python 3.12.4 和 PyTorch 2.7.1+cpu。在独立环境可用 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`。程序用双精度，固定随机种子。不同平台的末几位可能变化。

```bash
cd examples/language-models/recurrence
python features.py
python dynamics.py
python realization.py
python structured.py
python selective.py
python ssd.py
python writes.py
python constraints.py
python chunks.py
python records.py
```

| 实验和预存结果 | 值得对照的量 |
|---|---|
| [核特征](./features.py) · [结果](./results/features.txt) | 先比较同一核的显式和递推算法，再与 Softmax 比较。改变随机种子可观察扩宽时的波动。 |
| [状态方程](./dynamics.py) · [结果](./results/dynamics.txt) | 卷积核不含直通项。把非零入口移除，观察哪些行改变。 |
| [最小实现](./realization.py) · [结果](./results/realization.txt) | 比较两维、五维和换过坐标的状态。只把严格晚于切分的脉冲响应放进 Hankel 矩阵。 |
| [结构化核生成](./structured.py) · [结果](./results/structured.txt) | 由前两个 LegS 坐标构成连续系统，分开计算双线性离散后的有限核和误用无限响应的差别。 |
| [选择性递推](./selective.py) · [结果](./results/selective.txt) | 整段生成系数后显式展开，与逐步更新对照。第九项的卷积窗口相同，输出仍可能不同。 |
| [Mamba-2 对偶](./ssd.py) · [结果](./results/ssd.txt) | 先算四步矩阵和跨切分秩，再测非零入口、尾块和中途保留率为零。 |
| [定向更新](./writes.py) · [结果](./results/writes.txt) | 对照自动求导，改变键夹角和长度。 |
| [多键约束](./constraints.py) · [结果](./results/constraints.txt) | 只改第三个目标值，再比较在线更新与伪逆解。 |
| [分块残差](./chunks.py) · [结果](./results/chunks.txt) | 先用同一份 U、W 代入两个入口。逐步、并行前缀、三角求解与预计算比较全部行、出口和梯度。后两组故意截断或清空历史。该程序从同目录的 ssd.py 引用区间乘积。 |
| [四种历史表示](./records.py) · [结果](./results/records.txt) | 穷举 512 条写入与提问组合，先算同一状态内的最小均方误差，再训练读出层。最后改变核特征，保留次序。 |

## 可选的 Qwen3.5 文本主干

仅使用 [Qwen3.5-0.8B 的这个版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。按上游许可使用。权重约 1.75 GB，不随实验包分发。实际用 Python 3.12.13、PyTorch 2.9.0+cu126 的 CPU 路径、safetensors 0.7.0、tokenizers 0.22.2 和 huggingface_hub 1.14.0。模型用 FP32 运行，需为展开的参数和临时副本留出数 GB 内存。无需 GPU。

在上面的程序目录中，另建 Python 3.12 环境。下载命令只取指定文件。已有这份快照时，可把 `MODEL` 指向本地目录，跳过下载。

```bash
python -m venv /tmp/qwen-recurrence
source /tmp/qwen-recurrence/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install safetensors==0.7.0 tokenizers==0.22.2 huggingface_hub==1.14.0
MODEL="$HOME/.cache/qwen35-recurrence"
hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  config.json model.safetensors.index.json tokenizer.json tokenizer_config.json \
  model.safetensors-00001-of-00001.safetensors --local-dir "$MODEL"
python backbone.py "$MODEL"
python fork.py "$MODEL"
```

如果命令行无法获取仓库元数据，也可以从上面的固定版本页面逐一下载同名的五个文件，保留原文件名放在同一目录。实测权重分片的 SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。

- [独立实现](./backbone.py)用单条、无填充、从位置零起的纯文本，直接从权重逐层计算。矩阵按键维、值维排列。追加不修改旧状态。[记录](./results/backbone.txt)里的 `none / conv / matrix / both` 代表在八项之后清空哪些状态。`TV` 为逐行词表概率的总变差距离，`last top` 是末行最高分编号。
- [分叉](./fork.py)固定另一个后缀和后继输入，比较快照、重放、只截短全注意力三种情况。[记录](./results/fork.txt)中的入口误差按卷积、矩阵、全注意力 K、V 排列，分别在该类全部层上取最大绝对差。

## 对照两版 Transformers

只需一种版本也可以完成一组比较。按需在上述环境中安装对应版本。若已有可选加速库，请另建干净环境，这里要比较 PyTorch 分支。程序不会下载模型或执行外部模型代码。

```bash
python -m pip install transformers==5.8.1
python framework.py "$MODEL" --trace /tmp/qwen-581.pt
python compare.py "$MODEL" /tmp/qwen-581.pt
```

要复现另一组，把安装版本改为 `5.5.3`，两处文件名改为 `/tmp/qwen-553.pt`。中间文件由 [framework.py](./framework.py) 保存，只供本地 [compare.py](./compare.py) 读取。仅比较本版本的切法时，可以省略 `--trace` 和最后一条命令。

| 版本 | 整段、单行、两行与后继 | 对照独立实现 |
|---|---|---|
| 5.5.3 | [两行追加的偏差](./results/transformers-5.5.3.txt) | [清空两类状态时与该分支接近](./results/compare-5.5.3.txt) |
| 5.8.1 | [同样的输入和比较条件](./results/transformers-5.8.1.txt) | [完整保留入口时与该分支接近](./results/compare-5.8.1.txt) |

每版末尾还列出 67 项的对照。把前八项重复八次再接前三项，输出位置 63–66 与先算 63 项、再逐项追加的结果比较。最后单列第 0 层矩阵的最大差。这组输入跨过内部 64 行块长，没有调用带历史的多行路径。

在前面的十项对照中，`state errors` 和框架记录里的 `state max` 只看第 0 层的卷积与矩阵、第 3 层的 K 与 V。逐层输出则覆盖全部 24 层。脚本里的 0.001 是捕捉本组明显分歧的宽松断言。结果文件给出了实际误差。没有测生成速度、长序列精度、图像输入或融合内核。

## 成对地名预测

在本目录运行 `python pairs.py`。仅用标准库，从[256 条原始读数](./results/city-rows.txt)复算[每一侧、同对两侧和换句式后的结果](./results/pairs.txt)。表格没有标题，依次是变体、组内配对编号、交换前后标记、提示、目标城市、全词表最高分编号、目标概率、竞争项概率、两项的对数概率差。列用制表符分开。每对交换两个地名，问句保持不变。

若要重新运行模型，沿用上面的五个文件和 **Transformers 5.8.1** 环境。在本目录执行

```bash
python cities.py "$MODEL" --details /tmp/my-cities.tsv
python pairs.py /tmp/my-cities.tsv
```

[模型程序](./cities.py)读取本地文本主干，使用 CPU、FP32、eager 注意力和四个计算线程。预留数 GB 内存，运行时不下载文件。省略 `--details` 只打印[分组统计与中间表示](./results/cities.txt)。输入是直接拼接的短文本，没有对话模板。提示加答案要重新分词，核对前缀不变且只追加一个编号。若改用多词元地名，需要调整计分方法。换程序版本或运算库后，先比较分词和计分口径，再比较分数。
