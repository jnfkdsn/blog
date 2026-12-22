# 模型规模、消融和陌生架构

第 43–45 章的程序可以分别运行。从 blog 仓库根目录或解压后的 `language-models` 目录进入 `examples/language-models/research`。随包带有一组可以直接阅读的结果。若希望先独立完成第 45 章的预测，只打开 [case.json](./case.json)，暂时跳过本页最后一节。

## 第 43 章　怎样分配计算预算

Python 3.10 以上的标准库即可。命令只读随包数据，向终端输出结果。

```bash
cd examples/language-models/research
python ledger.py
python fit.py
python sensitivity.py
```

[矩阵计数](./ledger.py) · [结果](./results/ledger.txt)　修改序列长度、头宽、窗口和专家数，先预判哪几项会变化。计算量按一次乘加两次浮点运算计，没有测量设备时间。

[缩放拟合](./fit.py) · [结果](./results/fit.txt)　前八档估计第九档，也能只取前五档预测第六档。默认用离散最优点，另有固定指数和三点二次插值。用目标档的候选尺寸决定选哪一个，再查对应损失。若已根据第九档结果修改方法，要为它另找检验数据。

[逐档替换](./sensitivity.py) · [结果](./results/sensitivity.csv)　`base` 行使用前八档的原始最优点。其余各行只替换 `swap` 指定的一档，`old` 和 `new` 为该档前两名的模型大小，`gap` 为损失差。观察回归系数、外推规模 `prediction` 与选择 `pick`。`weight` 是这一档的对数规模变动在外推上的系数，`regret` 是所选候选相对于留出档实测最低点的损失增量。记录的尺寸均以参数个数为单位。

[114 个测点](./runs.csv)节选自 Porian 等的[公开实验表](https://github.com/formll/resolving-scaling-law-discrepancies/tree/0dc60d91b8a525858a3067fc9e4a46ff5374cc6f)，附[原许可](./runs-license.txt)。原表 `experiment_results.pickle.xz` 的 `hparams/warmup/decay` 取 `base/short/chinchilla`，每条记录采用 `val/loss` 最后一个非空点。`rw` 和 `owt2` 为两份语料，`k` 对应 10¹⁷ × 2ᵏ FLOPs，按记录步数算出的值与名义档位相差不超过 1%。`N` 为论文这一口径下的规模，`d` 和 `layers` 为宽度和深度，`row` 是原表索引，`max_step` 为计划步数，`validation_step` 为最后一次有记录的验证步，`loss` 为该点损失。批次为 256 条，每条 2,048 个位置。仅比较同一语料内部的结果。

## 第 44 章　结构、训练和证据位置

随包记录用 Python 3.12、PyTorch 2.7.1 CPU、单线程生成。下面在当前目录中使用一个新环境。训练权重每次由种子重新生成。不同实现的舍入差异可能改变后期训练结果，先核对结构限制和配对方式。

```bash
python -m venv /tmp/lm-ablation
source /tmp/lm-ablation/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python trial.py
python ablate.py > /tmp/interventions.csv
python bridge.py
python stress.py > /tmp/stress.csv
python repeat.py > /tmp/repeat.csv
python heads.py
deactivate
```

- [trial.py](./trial.py) 训练两套模型，保留第一层局部窗口，切换第二层的可见性。对照[计数和短测](./results/trial.txt)。
- [ablate.py](./ablate.py) 保存[390 条观测](./results/interventions.csv)。`train` 为训练方案，`local` 两层局部，`global` 末层全局，`copy` 末层全局且训练时 B 总与 A 一致。`wide` 为测试时末层掩码，1 代表全局。`T` 是输入长度，`d` 是证据的距离。`agree/conflict` 分别为下标一致和相反时的准确率。
- [bridge.py](./bridge.py) 用种子 0 重新训练一套局部模型，只交换第 12 行的第一层输出。随后读取**随包**的 `results/interventions.csv` 汇总训练曲线和预算。[核对记录](./results/bridge.txt)。若要汇总刚生成的数据，可用 `python bridge.py /tmp/interventions.csv`。
- [stress.py](./stress.py) 逐对改变 A，在相同背景下增加普通前缀、交换位置或重复 B。所有模型在测试时都开放末层全局连接。[60 条记录](./results/stress.csv)中的 `both` 为整对成功率，`delta_p1` 是改变 A 前后给答案 1 的概率之差的平均值。所有 CSV 中的准确率都在 0 到 1 之间。
- [repeat.py](./repeat.py) 固定同一批 64 行的第一层输出，只变第二层末行能读取的前缀副本数。`max_hidden_diff` 为 48 个副本相对位置 3 的最大分量差，[记录](./results/repeat.csv)保留每个种子和可见数量。
- [heads.py](./heads.py) 对两个头分别控制前缀可见性。按 00、10、01、11 的顺序看[四组读出](./results/heads.txt)，第一位控制头 0。种子 3 的第一个联合失败样本还保留各个中间量的偏差。单独检查前馈之前的 LayerNorm 时，先按各自行方差复算，再只把分母固定为 00 的值，看可加性有何变化。程序另将 48 项替换为一个带对数修正的代表，比较完整读出与合并后的分数和预测。

## 第 45 章　配置、文件头与一次分块前向

[配置](./case.json)来自[固定版本的 Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/config.json)的 `text_config`，移除了模型名、数据类型和四个空字段。下面只查文本主干。前两项核对无需 PyTorch。

```bash
python map_layers.py
```

[形状与缓存计数](./map_layers.py)假定这份模型的层型、头数与投影规则，只比较 20 和 19 两种共享层数。可选用有权访问的[原检查点](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53)前 263,960 字节核对文件头。仅取前 8 字节的长度和 263,952 字节的 JSON。服务器不支持范围请求或版本不匹配时，请直接看[已保存的核对结果](./results/map.txt)。

```bash
curl -fLsS --range 0-263959 --max-filesize 263960 -o /tmp/lm-e2b.header \
  'https://huggingface.co/google/gemma-4-E2B/resolve/433813a669639fd7eaa83155828e9000ed357d53/model.safetensors?download=true'
python map_layers.py --header /tmp/lm-e2b.header
```

[参考类对照](./reference.py)可沿用第 38–40 章的模型环境。以下给出独立安装的命令。程序不下载权重，直接用本地配置构造模型。

```bash
python -m venv /tmp/lm-sharing
source /tmp/lm-sharing/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.8.1 tokenizers==0.22.2 huggingface_hub==1.14.0 safetensors==0.7.0 pillow numpy jinja2
python reference.py
deactivate
```

[记录](./results/reference.txt)来自 PyTorch 2.9.0+cu126 的 CPU 路径。原尺寸只在 `meta` 上检查模块和形状。分块前向用 35 层窄模型、随机权重、固定编号和 eager 实现。先验证同一模型的整段和分块结果接近，先在共享 20 层时分别干预第 15、13 层，再对两种配置分别干预第 14 层。每次只让查询 511 少读键 0。保存两行追加后、下一行输入前的 15 或 16 组历史，核对哪一层的哪个位置发生了变化。程序不评价检查点生成质量和 GPU 性能。

独立选做可从[另一份原始配置](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/config.json)开始，自选问题。另有[配置类](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/smollm3/configuration_smollm3.py)、[模型实现](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/smollm3/modeling_smollm3.py)与[权重索引](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/model.safetensors.index.json)供查阅。
