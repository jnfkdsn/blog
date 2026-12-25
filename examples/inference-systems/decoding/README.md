# 采样、搜索与结构化生成

[从采样分布读起](https://jnfkdsn.github.io/blog/book/courses/inference-systems/decoding/filters.html) · [返回推理工程](../README.md) · [实验环境](../../environments/README.md)

下载整份实验包，进入 `examples/inference-systems/`。以下命令只用 Python 标准库。默认读包内的记录，不联网，不写文件。运行时保留 Python 断言。

```bash
python3 decoding/sampling.py
python3 decoding/sensitivity.py
python3 decoding/search.py
python3 decoding/vocabulary.py
python3 decoding/grammar.py
python3 decoding/parser.py
python3 decoding/condition.py
python3 decoding/controls.py
python3 decoding/spellings.py
```

## 从一次局部选择跟到父行

- [第 32 章](./sampling.py)按温度和截断顺序计算概率，随后对已知的四项分布和错误的均匀分布做频率检验。最后交换两条请求的抽样顺序。[对照记录](../results/decoding/sampling.txt)
- [截断的敏感性](./sensitivity.py)用第一项的微小偏移与[两份完整分数](../results/inflight/scores.json)比较阈值两侧，分开报告 TV 和按编号使用同一均匀数时的分歧率。输出中的旧下界只用原设备摘要计算。[对照记录](../results/decoding/sensitivity.txt)
- [第 33 章](./search.py)用有理数表示两步树的整句概率，恢复每个父节点下的条件概率，并给出剪枝结果。带 EOS 和长度上限的另一棵树有两种返回数量。`search_many` 分开设定活跃宽度和完成名额，`_` 表示 EOS。最后三行对比三个目标下返回一份答案的停止时刻。可调整奖励，检查提前停止和完全展开的结果。[对照记录](../results/decoding/search.txt)

在 torch-cpu 环境（记录使用 PyTorch 2.7.1+cpu）运行 `python3 decoding/branches.py`。它把上面的父行和新增编号交给[两层分页执行器](../engine/inflight.py)，共享前缀、复制尾页、读回并释放。模型本身不参与两步树的概率设定。对比[记录](../results/decoding/branches.txt)中两次同父并批与一次同父依次执行，检查页号、复制次数、峰值和后继。默认的页池复制只读切片的引用，最后两组改成独立张量，另计副本的数据大小。若想缩减页池，容量还要足够支持最后两个孩子同时追加编号 9。

## 在 CPU 上复算词元掩码和条件概率

- [第 34 章](./vocabulary.py)直接使用[基础词表中能形成边的 48 项](../results/decoding/vocabulary.json)，对四个规范 JSON 字符串重建词元转移图，核对剩余预算、指定答案的最短路径和不同长度的拼法数。路径数用词元图与字节子串分别计算。[对照记录](../results/decoding/vocabulary.txt)
- [第 35 章](./grammar.py)枚举含多种解释的括号串，用完整字符串匹配检查增量状态。把词表中的 `)]` 换成 `))`，先判断哪些同栈顶前缀会互换可行性。末尾的断言对应原词表，改词表后需随之调整。[对照记录](../results/decoding/grammar.txt)
- [递归的 JSON 子集](./parser.py)用不可变栈跟踪对象和数组内部的调用。先检查词元 788 的两个字节，随后对标准库解析与重编码做整串对照。[栈轨迹](../results/decoding/parser.json)按试读前、读引号后、读冒号后排列。每条栈从底到顶列出，最外层的启动帧省略。
- [第 36 章](./condition.py)从[设备采集记录](../results/decoding/model.json)重走五档预算，再计算四条路径的概率。它核对允许集合、每个候选的分数排名和还原出的字符串。另有一条 13 步路径只在第三步指定短拼法，随后重新执行模型。最后一行把结束条件改为文本写完就停止。[对照记录](../results/decoding/condition.txt)
- [目标 JSON 的三种最短拼法](./spellings.py)用[25 行分数](../results/decoding/spellings.json)复算三条完整路径及其条件后缀。先查八步后拼出的字节，再比较第九步、剩余五步和包含 EOS 的整条路径。[对照记录](../results/decoding/spellings.txt)
- [验证对照是否完整](./controls.py)先检查正常记录，再在内存中修改副本。让非赢家变成 NaN，让赢家保持第一却不再与另一预算同分，或撤掉一个实验组。每份被改过的记录都应被拒绝。[对照记录](../results/decoding/controls.txt)

## 用本地模型重新采集

先给环境变量 `Q3` 赋值，指向[固定版本](../cases/qwen3.txt)的 Qwen3-1.7B 目录。第一条命令仅需要其中的 tokenizer.json 和 config.json。它从完整基础词表重新找出可用词元，输出应与包内 vocabulary.txt 相同。若修改输出语言，务必先从完整词表重新计算。

```bash
python3 decoding/vocabulary.py "$Q3" pieces.json
HF_HUB_OFFLINE=1 python3 decoding/model.py "$Q3" > run.json
python3 decoding/condition.py run.json
HF_HUB_OFFLINE=1 python3 decoding/spellings.py --capture "$Q3" > spellings-local.json
python3 decoding/spellings.py spellings-local.json
```

第二条和第四条命令需要 qwen3-gpu 环境及完整权重。记录使用 RTX 4060 Laptop GPU、PyTorch 2.9.0+cu126、Transformers 5.5.3，BF16、Flash SDPA。沿用[连续前向](../engine/qwen3.py)，每个词元前缀从头计算。完整输出层分数转为双精度后计算对数概率。`field.trials` 中每一步依次保存自动机状态、剩余步数、候选编号、选中编号与未受约束的最高分编号。同一试次的 `scores` 逐行保存候选分数，与候选编号顺序一致。`field.forced` 只在第三步指定编号 3252。`words.rows` 的 logp 保留全词表归一化后的值。`spellings.py` 使用相同提示，但将三条最短路径的每个词元前缀分别送入模型。只合并编号完全相同的历史，按完整词表计算对数归一化常数。切换权重、提示、终止条件或计算精度都可能改变结果。

`condition.py` 核对本课指定的五档预算与单点干预，包括自由生成的共同前缀、掩码差异及相同历史下的共同候选分数。换设备若出现不同的前缀或排名，先比较原始数据，不能继续引用本课的单变量对照结论。这里的语法和条件化算法用于核对生成规律。没有在同步服务中启用受约束的并发搜索，实验也没有测量生产引擎掩码生成的速度。

## 从现有结果继续研究

同一个字符串可能有许多切分。增加预算后，多出来的路径会让它更常出现吗？可以自己选一组能穷举的文本，考察路径数、模型赋予它们的总概率和实际解码策略之间的关系。

若无法遍历全部后缀，怎样判断一个近似成功率对最终分布的影响？第 36 章的完整概率树给出了一种参照。哪些位置值得把估计做得更准，取决于希望保留整句分布的哪些性质。
