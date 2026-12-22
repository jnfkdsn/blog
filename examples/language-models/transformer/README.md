# Transformer 的结构与计算

[课程首页](../../../docs/book/courses/language-models/index.md) · [第一专题的程序](../text/README.md)

在 `examples/language-models/transformer` 中运行。表中前七个程序使用 Python 3.12、PyTorch 2.7.1+cpu，在 CPU 上使用双精度和一个计算线程。保留同目录的 `decoder.py`，位置与残差实验会从中直接导入函数。脚本不下载模型，也不需要网络。

| 命令 | 可以核对的结果 |
|---|---|
| `python3 attention.py` | [感受野、状态数量、查询和干扰项、缩放、掩码、两个头与两层前缀平均](./results/attention.txt) |
| `python3 position.py` | [单对旋转、两对旋转与未旋转通道、整体平移和只改末位](./results/position.txt) |
| `python3 block.py` | [归一化、雅可比矩阵、激活函数、门控顺序与逐位置计算](./results/block.txt) |
| `python3 decoder.py --export local.json --trace local-trace.json` | [训练、分层输出、干预、采样与 PyTorch SDPA 对照](./results/decoder.txt) |
| `python3 translation.py` | [双向和因果编码、每层的自注意力与交叉注意力、删除末列和固定源端的对照](./results/translation.txt) |
| `python3 mechanisms.py --export local-questions.json` | [查表证明的枚举、注意力排名、跨层权重比和第一层输出替换](./results/mechanisms.txt) |
| `python3 exceptions.py` | [筛选两行替换仍失败的原题，保留假设供检验](./exceptions.py) |
| `python3 llama_check.py` | [把 3,924 个参数转到 LlamaForCausalLM 的两种结果](./results/llama_check.txt) |

## 两层查表模型

`decoder.py` 使用随机种子 23、Adam、学习率 0.02、全批量更新 120 步。所有 486 种组合都参与训练。`data()` 生成十项一组的完整记录，前九项是输入，倒数两项分别监督位置 7、8。`inspect` 用同一组参数比较三种遮挡和两次调用。省略 `--trace` 时不打印末端分解。传入导出路径会覆盖该路径上的文件，请使用自己的文件名。

[权重存档](./results/state.json)按 PyTorch 的参数名保存，[路径图使用的逐行记录](./results/trace.json)保留两种输入在三套掩码下的表示和词表分数。可将新生成的 `local.json` 与 `local-trace.json` 和存档对照。训练轨迹可能随版本改变。图展示的是固定参数下的一次数值比较，保留掩码可达性与模型实际利用信息之间的区别。

## 从同一份权重检验查找机制

`mechanisms.py` 读取 `results/state.json`，只把八个提示编号交给网络。它先用三条记录分别比较手工构造和训练模型的答案。`residual_terms` 将第一层注意力增量按头拆开，前馈增量按中间通道拆开，求和对照位置 7 的第 0 个坐标。排名统计按名字找记录，保留同色记录，另在同一次前向里只比较前三列。切换提问与层数的图使用[三组查询行和最终预测](./results/questions.json)。改变第一条记录后的权重比还会与查询、键计算出的分数差核对。

每条提示有两个只改变目标颜色的版本，共 972 对有方向的比较。`patch_rows` 从新题取出第一层结束时的记录行、提问行、这两行或全部八行，替换到原题并从第二层继续。统计预测变为新颜色的次数，并按原题第一层是否有头把目标排第一，单列 174 对比较。最后一项还逐元素比较概率，检查是否恢复了新题。保留其余行时，混合后的中间状态未必来自一个自然输入。

## 追踪同时替换两行仍然失败的题

先运行 `python3 exceptions.py` 查看原题。它只从两边原本都答对的题中筛选。对同一批题用 `python3 exceptions.py --also 4` 再替换第 4 行，或用 `--enumerate` 枚举剩余行的所有子集。行号从零开始。每次都从未改动过的两份第一层输出重新取行。

用 `--snapshot local.json` 可改读上面 `decoder.py` 导出的同结构权重。成功指新颜色排在词表第一。最后一个数比较的是新旧两种颜色的分数，两种判断未必一致。把所有行都换成新题的表示必须能还原新题分数。出现几道例外由权重决定。

## 框架核对

`llama_check.py` 另用 PyTorch 2.9.0+cu126 和 Transformers 5.5.3 的 eager 实现，仍在 CPU 上，用 FP32 读取固定的 `results/state.json`。模型结构和参数均来自本目录，所有权重由同一份文件覆盖。第一次原样装入各层，第二次只重排每头 Q、K 的输出通道。比较第一层归一化、旋转前后的查询和注意力权重，再对照第一层输出和全部词表分数，容差见脚本。查询比较采用相同的坐标顺序。这里没有测量预训练模型的质量或任何设备的执行速度。

`translation.py` 另用种子 29，随机构造一个双向编码层和两个带交叉注意力的解码层。英语和中文编号分别保存在 `SOURCE` 与 `TARGET`。计算只用到目标前缀，比较相同源或目标条件下的逐行差异。
