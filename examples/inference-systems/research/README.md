# 大模型推理原理 · 综合实验与独立研究

[独立研究实践](https://jnfkdsn.github.io/blog/book/labs/inference-research.html) · [课程首页](https://jnfkdsn.github.io/blog/book/courses/inference-systems/) · [完整工程环境](../README.md)

在 `examples/inference-systems` 目录运行。除最后一项外均为 Python 3.10+ 标准库。使用正常的 Python 断言模式。保留相邻的 `engine`、`decoding`、`speculation`、`quality`、`results` 等目录。CPU 模型还需要包内的 `examples/shared/models`。

```sh
python3 research/joint.py
python3 research/drift.py
python3 research/release.py
python3 research/pairs.py research/plan.csv research/readings.csv
python3 research/verify_batch.py
```

## 用已有程序建立对照

- [验证行与 KV 页](./joint.py)沿用[条件接受率](../speculation/budget.py)，用 `choose(rates, lengths, width, row_limit, free)` 返回每条请求的总行数或 `None`。各参数依次为每条请求的条件通过率序列、已提交长度、页宽、验证行上限和实际空闲页。每条至少一行。替换策略时用[页池](../engine/pages.py)检查真正取得的页，在小输入上保留枚举作为参照。示例预留程序固定请求顺序 B、A，所有复制都同步完成。最后用独立的双请求算例检验起草前和起草后分配时的概率差。[分配记录](../results/research/joint.txt)
- [从单步到完整序列](./drift.py)读取[前缀分数](../results/quality/tree.json)。`scores[h]` 是前缀字符串 `h` 的十个原始分数，空前缀为 `""`，后继按数字 0 到 9 排列。`kernels` 调用[采样器](../decoding/sampling.py)，`levels` 产生含零概率在内的各层前缀表。自备另一份模型分数时，可分别运行 `levels` 并用 `tv` 比较末层。`compare` 中首次删除的等式只检验同一原分布经 Top-p 截断的情形。末尾还读取第 36 章的六行分数，比较整词与拆分拼法合并前后的 TV。[分布记录](../results/research/drift.txt)
- [生成长度与页竞争](./release.py)中的 `serve(capacity, p, u, hold)` 依次设置总页数、A 的阈值、第一次采样的均匀随机数和是否延后释放。每轮至多两条请求，按时答对用 1 表示。`hits_AB=01` 表示只有 B 按时答对，`A_KV` 为 A 释放前的有效位置数。`run=A/AB/-` 表示 A 先执行一轮，第二轮两条都执行，第三轮空闲。量纲是教学时钟。[交付记录](../results/research/release.txt)
- [两层模型](./verify_batch.py)选用上述两种可行预算，调用 `MiniPages.execute` 和 `verify`，对照未分叉的整段前向。提议为检查提交路径而构造。运行不下载权重，不测性能。[执行记录](../results/research/verify_batch.txt)

## 用新材料做一项独立比较

[pairs.py](./pairs.py)只适用于先按项平均、再对实验单位等权平均的问题。它不执行策略，也不替你决定谁胜出。输入是两个带表头的 UTF-8 CSV 文件。

| 文件 | 列 | 含义 |
|---|---|---|
| [计划](./plan.csv) | `group,split,unit,case` | 来源组、探索或检验、实验单位、单位内计分项 |
| [观测](./readings.csv) | `unit,case,arm,value` | 对应单位与项、方案、同量纲的有限数值 |

同一来源组只进入 `fit` 或 `test` 之一。单位名在全表唯一标识一个单位，可以有多个不同的 `case`。对每个计划项，`base` 与 `new` 各交一行。程序按双精度浮点数读取。若记录的是大整数时间戳，先用整数相减得到相对时长，再选择合适的单位。另存两个文件再运行 `python3 research/pairs.py PLAN.csv RESULTS.csv`。把所有运行失败、超时等按事先约定的办法计分，并保留原始事件。若某项无法定义数值，不要随意补零，改用与研究问题相符的分析。

[示例输出](../results/research/pairs.txt)按单位列出计分项数、两个均值和差值（新减旧）。汇总只使用 `test`。对样例删去一条观测，甚至同时删除同一项的两种观测，清单仍能检出缺失。检查器看不出清单本身漏了哪些输入，也不能从两个名字推断数据是否来自同一来源。样例是检查文件格式的虚构数据。

想研究快照恢复，可以从[已有测量方法](../recovery/README.md)开始。若要比较候选预算、按时交付或解码耗时，另有[候选与工具](../quality/README.md)和[跨模型预测](../transfer/README.md)。保留公开样例用于调试，独立结论需要另行准备输入。
