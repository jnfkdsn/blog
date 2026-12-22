# 从两字任务到分块训练

本目录对应《Transformer 与现代语言模型》第 11–15 章。程序只在 CPU 上运行，不下载模型。[第 20 步的权重与记录](./results/copy.json)已经随文附上，可以直接复算，不必先训练。

## 准备文件和环境

从 blog 仓库根目录进入。使用 Python 3.10 或更新版本和 PyTorch。本次记录用 Python 3.12、PyTorch 2.7.1+cpu，固定单线程、CPU 双精度。初始化先按 PyTorch 默认浮点类型创建，再转为双精度。`decoding.py` 只用 Python 标准库。

```bash
cd examples/language-models/generation
python copying.py
python coverage.py
python scoring.py
python decoding.py
python cache.py
python rotary.py
python gradients.py
python diagnostics.py
python masks.py
python practice.py
```

若单独下载文件，保留下面的相对位置。除 `decoding.py` 与 `rotary.py` 外，各程序通过 [copying.py](./copying.py) 读取同一份解码器定义。`rotary.py` 使用第 9 章的程序与权重。`diagnostics.py` 同时调用本章的缓存、梯度和旋转位置程序。

```text
examples/
  shared/models/mini_decoder.py
  language-models/
    transformer/decoder.py
    transformer/results/state.json
    generation/
      copying.py   coverage.py   scoring.py
      decoding.py  cache.py      rotary.py   gradients.py
      diagnostics.py   masks.py   practice.py
      results/copy.json
```

可从[课程仓库](https://github.com/jnfkdsn/blog/tree/main/examples)一次取齐上述文件。若只取本章的文件，还需[网络定义](../../shared/models/mini_decoder.py)、[查表模型](../transformer/decoder.py)和[查表权重](../transformer/results/state.json)。

## 从自己的检查点继续

```bash
python copying.py --seed 28 --steps 20 --export runs/mine.json
python scoring.py --snapshot runs/mine.json
python cache.py --snapshot runs/mine.json
python gradients.py --snapshot runs/mine.json --prompt 乙甲
python diagnostics.py --snapshot runs/mine.json --prompt 甲乙
python practice.py --snapshot runs/mine.json --prompts 甲甲 乙甲
```

`--export` 会创建缺少的父目录。默认训练 20 步、种子 17。默认读取 `results/copy.json`，实验权重请另存。`--snapshot` 接受同一结构、同一词表的 JSON。`coverage.py` 的前半段仍会自己做四组训练，末尾的均匀计分和改答案实验才读取指定文件。`--prompt` 可以在四条提示中任选一条。它控制 `scoring.py` 的两种续写、`gradients.py` 的跨块梯度和 `diagnostics.py` 的切分实验。`updated p` 指更新后正确首字的概率。汇总的留出题和掩码实验仍按原先的全组输入计算。使用另一份权重时，`diagnostics.py` 略过独立的第 9 章旋转位置实验。

[检查器](./practice.py)把每行分数、每层缓存和各参数梯度与整段参考比较。也可以直接从自己的程序调用 `check(model.eval(), ids, labels, future, kv_heads=2, restored=reloaded.eval())`。`model(ids, past)` 返回本块的词表分数和按层排列的整份 KV，每层是一对形状为 `[批次, KV 头数, 位置数, 头宽]` 的张量。首次 `past=None`。示例参数 2 要换成自己的 KV 头数。`restored` 是可选的独立重载副本。三份输入同形，至少四列，标签已与计分行对齐，忽略项为 -100，末行需要计分。`future` 只改每条输入的最后一项。关闭随机层，保留求导。默认容差适合 CPU 双精度的小模型。

[32 次训练](./masks.py)只要求正确分块与同一模型的整段前向接近。[错误掩码的分差和排名](./results/masks.txt)是观测。换初始化、步数或计算库，训练轨迹与这些数值都会改变。

## 从哪里开始读输出

- [两字训练](./results/copying.txt)中，甲甲、乙乙组成固定整批，甲乙、乙甲只做观察。`step` 是已经完成的更新数。权重文件的 `rows` 有原文、实际输入、目标、两行分数和概率、逐步贪心选择与停止原因。五列依次为垫、始、止、甲、乙。训练导出不包含优化器状态。
- [覆盖实验](./results/coverage.txt)对每种出题方式使用同一批 32 个种子。四个提示位置固定，加入训练集的题目不再是留出题。星号表示达到生成上限。另换入错误的标准答案检查因果依赖。
- [计分对照](./results/scoring.txt)先按指定答案计分，再改变前缀。窗口实验使用另一段固定编号，训练时没有覆盖所有位置。`reset` 改变位置表下标。输出只用于核对索引和单位。
- [完整枚举](./results/decoding.txt)使用一张单独规定的条件概率表。`p` 是原模型的整句概率，`normalized` 是包含结束符的每步几何平均，`q` 是逐步 Top-p 产生的整句概率。抽样次数可以波动，解析概率独立计算。
- [缓存对照](./results/cache.txt)依次检查四个位置的全部切法、显式偏移与两种错误掩码、改动输入或权重、删除开头。[旋转位置](./results/rotary.txt)检查第 9 章的 486 道题，追加时始终使用正确编号序列作为参照。
- [梯度对照](./results/gradients.txt)从同一份快照独立开始每次计算。后半段照常求导，再手工把边界梯度传回前半段。中心差分分别更新和冻结历史。绑定版直接将输出参数替换为输入表，只在各自模型内比较。单步更新使用普通梯度下降，不覆盖已存权重。
- [验证盲区](./results/diagnostics.txt)先取消跨位置读取，再比较三种掩码的留出损失。另按层放开因果掩码，比较两行分数和每层完整 KV。旋转位置对照只统计新块内合法点积和概率。最后用同一份权重枚举三个切口，保留全部计分项，比较截断与完整求导。
