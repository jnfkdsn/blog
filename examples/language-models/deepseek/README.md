# DeepSeek-V4.1-Flash 的主干、增量前向与状态恢复

《Transformer 与现代语言模型》第 41–42 章。先让窄模型在 CPU 上生成天气短报，再对照整段前向、两步追加、分支恢复和窗口重放。读正式模型时另有两个程序检查公开的权重索引和局部参数。

## 从生成开始

在解压后的 `language-models` 目录或 blog 仓库根目录运行。沿用前面章节的 CPU 环境即可。实测 Python 3.12.4、PyTorch 2.7.1+cpu。新建环境时可用以下命令。

```bash
cd examples/language-models/deepseek
python3 -m venv /tmp/lm-ced
source /tmp/lm-ced/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python generate.py
python handoff.py
python limits.py
python recover.py
python window.py
```

五个程序都离线运行，不需要下载模型。第一次建议顺着 [generate.py](./generate.py) 进入 [ced.py](./ced.py) 的 `Model.forward`。`Prefix` 保存下次调用要用的信息，`Shared` 是本次调用里各层共用的临时结果。传入的 `Prefix` 会被更新。分叉时先复制，用旧快照重放时也要从未被改过的副本开始。

| 程序 | 先看什么 | 再改什么 |
|---|---|---|
| [generate.py](./generate.py) · [记录](./results/generate.txt) | 冻结主干，用八条短报训练七分类头。固定种子，生成「雨」「了」「止」。另用十行输入比较三个索引层，观察第 24、25 层如何为同一组位置分配不同权重 | 改采样种子，检查生成的最后一项何时进入主干。比较输入系数来自上一子层或本子层的分布 |
| [handoff.py](./handoff.py) · [记录](./results/handoff.txt) | 保持合成输入不变，两份四路表示各自从空缓存重建第 20 层全局记录。比较入选位置、注意力输出、写回与最终预测 | 保留加权和，换一种重新分配四条流的方法 |
| [limits.py](./limits.py) · [记录](./results/limits.txt) | 恢复正式的窗口和稀疏预算，运行 1,024 行和两次追加，分别与 1,025、1,026 行整段前向核对 | 长边界单独给定索引分数。改变旧块中一项的分数，预测它能否回来。最后一组检查同分时的并列选择 |
| [recover.py](./recover.py) · [记录](./results/recover.txt) | 两种正确续写分别对照从头计算。再故意只换一项旧状态，继续输入同样的两个字 | 在 `check` 里观察每层窗口、主 KV、索引键和半组。把注入错误的层从 14 换成 2 时，也要重定向观测点并重新判断断言 |
| [window.py](./window.py) · [记录](./results/window.txt) | 保留完整的全局历史，截短用于重放解码器的交界表示。比较末行分数和再输入一次后的分数 | 在 4、7、16 之间多试几个长度，预测可能有差异的第一层。注意程序以 1e−9 为可测阈值 |

`limits.py` 的 16,384–16,386 项只对单行候选筛选做算术对照。`choose` 和 `candidates` 按编号稳定处理同分项，生产实现的 `topk` 结果可能不同。硬件或框架版本变化时，离散选择与随机数也可能变化。检查断言前先核对输入和实际入选的编号。

## 窄模型保留了哪些依赖

| 对象 | 固定版本的文本主干 | 教学实现 |
|---|---|---|
| 主干层与全局来源 | 40 层，2、8、14、20 写全局，另有 24、28、32、36 重选 | 保留全部这些层和组完成规则 |
| 词表、宽度与专家 | 129,280，5,120 维，384 选 6 加 1 位共享专家 | 8 个输入符号，16 维，8 选 2 加 1 位共享专家。为简洁先算全部专家再按路由取结果 |
| 残差与条件记忆 | 四条流，20 步 Sinkhorn，1、14 层加入二至四元组 | 同样的读取和写回次序。每个长度改用一张小表和整数地址，省去词元规范化 |
| 注意力 | 64 个主头，32 个索引头。低精度、分组投影与位置旋转 | 各 2 个头，主头 8 维，索引头 4 维，固定频率。归一化增益取 1，省去量化和分布式计算 |
| 窗口、全局项、块宽、候选块 | 128、512、8、2,048 | 默认 4、3、2、4。窗口按时间存放。`limits.py` 恢复左列预算 |
| 训练和生成 | 使用发布权重，有可选的图像和草稿路径 | CPU 双精度主干，固定随机参数。仅 `fitted()` 训练输出头，`limits.py` 用未训练头。采样时将分布换为 FP32。纯文本、无草稿 |

本目录的相等性测试针对相同的教学参数。这里的 TV 和分数变化不能评价真实检查点的能力、速度或显存。

## 核对公开模型的投影

以下两项按需运行，均固定在 [314113f](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)。只有 `--fetch` 允许程序访问网络，需要命令行工具 `curl`。默认写入当前目录下的 `.cache/v41`，可用 `--cache` 修改。再次运行可省略 `--fetch`。也可用 `--local /path/to/model` 读取同版本原始目录。

```bash
python inventory.py --fetch
python projection.py --fetch
```

[清点程序](./inventory.py)只需要标准库，读取 `inference/config.json` 和约 7.5 MB 的权重清单，核对[各投影存在的层](./results/inventory.txt)。层名能证明存在哪些参数，具体怎样读写还要看[模型代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py)。

[投影程序](./projection.py)按[范围和 SHA-256](./signals.json)从第 2、23 号分片取两行真实嵌入与四个完整的第 20 层参数张量，合计约 5.4 MB。服务器若不能按范围返回，程序会因上限或摘要不符停止，不会继续下载完整分片。转为 FP32，把嵌入当作受控输入，检验[旋转顺序](./results/projection.txt)。它不加载完整模型，不求真实上下文的隐藏态。只看位置 0 的对照会漏掉什么，可以从两种写法里的旋转矩阵推导。
