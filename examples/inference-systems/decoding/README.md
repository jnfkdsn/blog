# 采样、搜索与结构化生成

[从采样分布读起](https://jnfkdsn.github.io/blog/book/courses/inference-systems/decoding/filters.html) · [返回推理工程](../README.md) · [实验环境](../../environments/README.md)

下载整份实验包，进入 `examples/inference-systems/`。以下前五条命令只用 Python 标准库。默认读包内的记录，不联网，不写文件。运行时保留 Python 断言。

```bash
python3 decoding/sampling.py
python3 decoding/search.py
python3 decoding/vocabulary.py
python3 decoding/grammar.py
python3 decoding/condition.py
```

## 从一次局部选择跟到父行

- [第 32 章](./sampling.py)按温度和截断顺序计算概率，随后对已知的四项分布和错误的均匀分布做频率检验。最后交换两条请求的抽样顺序。[对照记录](../results/decoding/sampling.txt)
- [第 33 章](./search.py)用有理数表示两步树的整句概率，恢复每个父节点下的条件概率，并给出剪枝结果。最后三行是带 EOS 和长度上限的另一棵树。可调整奖励，检查提前停止和完全展开的结果。[对照记录](../results/decoding/search.txt)

在 torch-cpu 环境（记录使用 PyTorch 2.7.1+cpu）运行 `python3 decoding/branches.py`。它把上面的父行和新增编号交给[两层分页执行器](../engine/inflight.py)，共享前缀、复制尾页、读回并释放。模型本身不参与两步树的概率设定。对比[记录](../results/decoding/branches.txt)中两次同父并批与一次同父依次执行，检查页号、复制次数、峰值和后继。默认的页池复制只读切片的引用，最后两组改成独立张量，另计副本的数据大小。若想缩减页池，容量还要足够支持最后两个孩子同时追加编号 9。

## 在 CPU 上复算词元掩码和条件概率

- [第 34 章](./vocabulary.py)直接使用[基础词表中能形成边的 48 项](../results/decoding/vocabulary.json)，对四个规范 JSON 字符串重建词元转移图，核对剩余预算并打印指定答案的最短路径。[对照记录](../results/decoding/vocabulary.txt)
- [第 35 章](./grammar.py)枚举含多种解释的括号串，用完整字符串匹配检查增量状态。把词表中的 `)]` 换成 `))`，先判断哪些同栈顶前缀会互换可行性。末尾的断言对应原词表，改词表后需随之调整。[对照记录](../results/decoding/grammar.txt)
- [第 36 章](./condition.py)从[设备采集记录](../results/decoding/model.json)重走五档预算，再计算四条路径的概率。它核对允许集合、每个候选的分数排名和还原出的字符串。另有一条 13 步路径只在第三步指定短拼法，随后重新执行模型。最后一行把结束条件改为文本写完就停止。[对照记录](../results/decoding/condition.txt)

## 用本地模型重新采集

先给环境变量 `Q3` 赋值，指向[固定版本](../cases/qwen3.txt)的 Qwen3-1.7B 目录。第一条命令仅需要其中的 tokenizer.json 和 config.json。它从完整基础词表重新找出可用词元，输出应与包内 vocabulary.txt 相同。若修改输出语言，务必先从完整词表重新计算。

```bash
python3 decoding/vocabulary.py "$Q3" pieces.json
HF_HUB_OFFLINE=1 python3 decoding/model.py "$Q3" > run.json
python3 decoding/condition.py run.json
```

第二条命令需要 qwen3-gpu 环境及完整权重。记录使用 RTX 4060 Laptop GPU、PyTorch 2.9.0+cu126、Transformers 5.5.3，BF16、Flash SDPA。沿用[连续前向](../engine/qwen3.py)，每个词元前缀从头计算。完整输出层分数转为双精度后计算对数概率。`field.trials` 中每一步依次保存自动机状态、剩余步数、候选编号、选中编号与未受约束的最高分编号。同一试次的 `scores` 逐行保存候选分数，与候选编号顺序一致。`field.forced` 只在第三步指定编号 3252。`words.rows` 的 logp 保留全词表归一化后的值。切换权重、提示、终止条件或计算精度都可能改变结果。

这里的语法和条件化算法用于核对生成规律。没有在同步服务中启用受约束的并发搜索，实验也没有测量生产引擎掩码生成的速度。
