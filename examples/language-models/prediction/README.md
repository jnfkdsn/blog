# 多词元预测与离散去噪实验

《Transformer 与现代语言模型》第 36–37 章。下载并解压语言模型实验包后，从 `language-models` 目录或 blog 仓库根目录开始。三个程序离线运行，短报写在程序中，无需模型文件。

```bash
cd examples/language-models/prediction
python denoise.py
```

[denoise.py](./denoise.py) 只需 Python 3.10 以上。第一组用四个二值位置比较 15 个非空遮盖和 24 种恢复顺序。第二组用有理数枚举「下」后两个位置的联合分布。两组采用不同的预测器。[结果](./results/denoise.txt)中的 `empty=zero` 是抽遮盖率、除以本次数量、空集计零后再乘序列长度的对照。

## 两次微型训练

实测 Python 3.12.4、PyTorch 2.7.1+cpu。可沿用第 34 章环境。新建环境时运行下面的命令。

```bash
python -m venv /tmp/lm-prediction
source /tmp/lm-prediction/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python mtp.py
python refresh.py
```

[mtp.py](./mtp.py) 对比并行头和串接模块最早发生变化的行。下标从 0 起，`None` 表示已输出的行都不变。解除辅助块的因果掩码、断开主干表示，分别观察答案泄露和反向路径。在 `rollback` 中先比较完整的两条辅助序列，再固定新查询、只用错最后一对键值，最后用前两行旧键值配合新末行恢复结果。初始化和训练结束后各测一次。训练阶段只优化主干预测与串接损失，更新 100 次后对照两种续写上的概率重合量。[结果](./results/mtp.txt)只描述这八条训练样本。检查真实 DeepSeek-V3 的参数时另见[第 34 章的局部读取程序](../depth/README.md)。

[refresh.py](./refresh.py) 复用同目录 `mtp.py` 的词表与短报，为「下雨」多填一个「止」，让每条回答占四个位置。两层单头网络训练 160 次，枚举全部遮盖，按每个位置的目标加权。固定参数后，对每条答案按全部 24 种顺序逐项计分，比较先平均概率与先平均负对数概率。再比较整段和两格分块恢复，再把上一轮提示的键值送入本轮。[结果](./results/refresh.txt)的 TV 只比较同一处空位。加入因果限制是结构对照，未按因果目标重新训练。

两次训练都使用 CPU 双精度和固定随机种子，末位数字可有差异。保留训练过程便于更换样本和结构。它们不需要加载 V3 或 LLaDA 的大模型参数。
