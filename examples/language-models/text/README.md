# 语言建模与文本表示的复算

从 [Transformer 与现代语言模型](../../../docs/book/courses/language-models/index.md) 第 1–4 章进入。程序直接在 CPU 上运行，输入文本、初始化和训练方法都在源码中，不需要下载模型。可以在 blog 仓库的 `examples/language-models/text` 内运行，也可将所需脚本保存在同一目录。

| 运行 | 同目录还需要 | 核对什么 |
|---|---|---|
| `python3 reports.py` | 无 | [八条短报](./results/reports.txt)的计数、平滑和无限生成反例 |
| `python3 pairs.py` | reports.py | [两轮合并](./results/pairs.txt)与同一文字的两条路径 |
| `python3 targets.py` | reports.py | [逐行的损失](./results/targets.txt)、拼接边界与绝对位置 |
| `python3 windows.py` | reports.py | [训练结果](./results/windows.txt)与可见窗口能达到的下界 |
| `python3 contexts.py --fit` | reports.py、pairs.py | [切分与样本权重](./results/contexts.txt)如何共同改变最优预测，四组训练与计数对照 |
| `python3 tying.py` | 无 | [两条梯度](./results/tying.txt)、一次更新前后的预测与六个参数的中心差分 |
| `python3 compare_hf.py` | reports.py、pairs.py、targets.py | [可选的框架核对](./results/compare_hf.txt)，用已给定的规则编码，检查损失接口，再核对两层模型拼接前后的分数和梯度 |

前两项只用 Python 标准库。运行 `python3 contexts.py` 也可以只做精确计数和理论损失计算。`targets.py`、`windows.py`、`contexts.py --fit` 和 `tying.py` 使用 Python 3.12.4、PyTorch 2.7.1+cpu，窗口实验固定种子 17、单线程、双精度，Adam 学习率 0.03，500 步。训练参数可能因版本不同有细微差异。窗口实验会检查相同输入的预测、与计数的偏差以及训练损失区间。它只测量对这组文本的拟合。

用 `python3 windows.py --export network.json` 可将中间那次训练的两字网络另存为 JSON。与[图中使用的权重](./results/window-network.json)对照，图中直接计算嵌入、隐藏向量和词表分布。把左侧权重置零只改这一次前向，和脚本中用固定起点重新训练的实验不同。

最后一项单独使用 Tokenizers 0.22.2、Transformers 5.5.3、PyTorch 2.9.0+cu126，所有张量仍在 CPU 上。它用指定的合并规则与 `ForCausalLMLoss` 接口核对章节推导。再在随机初始化的 GPT-2 上给两段文字加显式可见范围与位置编号，比较有效行的词表分数、损失和对嵌入表的梯度。种子 17，单线程，FP32，显式 eager 注意力。无需预训练权重，不测生成质量或推理速度。
