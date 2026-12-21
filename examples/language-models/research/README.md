# 模型规模、消融和陌生架构

第 43–45 章的程序可以分别运行。从 blog 仓库根目录或解压后的 `language-models` 目录进入 `examples/language-models/research`。随包带有一组可以直接阅读的结果。若希望先独立完成第 45 章的预测，只打开 [case.json](./case.json)，暂时跳过本页最后一节。

## 第 43 章　怎样分配计算预算

Python 3.10 以上的标准库即可。命令只读随包数据，向终端输出结果。

```bash
cd examples/language-models/research
python ledger.py
python fit.py
```

[矩阵计数](./ledger.py) · [结果](./results/ledger.txt)　修改序列长度、头宽、窗口和专家数，先预判哪几项会变化。计算量按一次乘加两次浮点运算计，没有测量设备时间。

[缩放拟合](./fit.py) · [结果](./results/fit.txt)　前八档估计第九档，也能只取前五档预测第六档。默认用离散最优点，另有固定指数和三点二次插值。用目标档的候选尺寸决定选哪一个，再查对应损失。若已根据第九档结果修改方法，要为它另找检验数据。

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
deactivate
```

- [trial.py](./trial.py) 训练两套模型，保留第一层局部窗口，切换第二层的可见性。对照[计数和短测](./results/trial.txt)。
- [ablate.py](./ablate.py) 保存[390 条观测](./results/interventions.csv)。`train` 为训练方案，`local` 两层局部，`global` 末层全局，`copy` 末层全局且训练时 B 总与 A 一致。`wide` 为测试时末层掩码，1 代表全局。`T` 是输入长度，`d` 是证据的距离。`agree/conflict` 分别为下标一致和相反时的准确率。
- [bridge.py](./bridge.py) 用种子 0 重新训练一套局部模型，只交换第 12 行的第一层输出。随后读取**随包**的 `results/interventions.csv` 汇总训练曲线和预算。[核对记录](./results/bridge.txt)。若要汇总刚生成的数据，可用 `python bridge.py /tmp/interventions.csv`。
- [stress.py](./stress.py) 逐对改变 A，在相同背景下增加普通前缀、交换位置或重复 B。所有模型在测试时都开放末层全局连接。[60 条记录](./results/stress.csv)中的 `both` 为整对成功率，`delta_p1` 是改变 A 前后给答案 1 的概率之差的平均值。所有 CSV 中的准确率都在 0 到 1 之间。
- [repeat.py](./repeat.py) 固定同一批 64 行的第一层输出，只变第二层末行能读取的前缀副本数。`max_hidden_diff` 为 48 个副本相对位置 3 的最大分量差，[记录](./results/repeat.csv)保留每个种子和可见数量。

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

[记录](./results/reference.txt)来自 PyTorch 2.9.0+cu126 的 CPU 路径。原尺寸只在 `meta` 上检查模块和形状。分块前向用 35 层窄模型、随机权重、固定编号和 eager 实现。先验证同一模型的整段和分块结果接近，再分别在第 15、13 层少读一个键。保存两行追加后、下一行输入前的 15 组历史，核对哪一层的哪个位置发生了变化。程序不评价检查点生成质量和 GPU 性能。
