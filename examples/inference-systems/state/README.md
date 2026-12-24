# 长历史的表示与读取

[第 21 章](https://jnfkdsn.github.io/blog/book/courses/inference-systems/state/error.html) · [第 22 章](https://jnfkdsn.github.io/blog/book/courses/inference-systems/state/bounds.html) · [第 23 章](https://jnfkdsn.github.io/blog/book/courses/inference-systems/state/absorption.html)

保留实验包原来的目录结构，在 `examples/inference-systems` 下执行。可以先用标准库复算选页和调度，或用 CPU PyTorch 运行合成输入的分页实验。这些入口都不用另取模型或数据集。

## 从已公开记录复算

只用 Python 3.11 以上的标准库。第一条命令读取 [diagnose.json](../results/state/diagnose.json)、[retrieval.txt](../results/state/retrieval.txt) 和[等容量换页](../results/state/exchange.json)。第二条改变局部误差门槛，保留原始测量。

```sh
python3 state/read.py
python3 state/read.py --threshold 0.15
```

- `layer` 用从零开始的层号 7、15、23。每个数组依次是该层的 16 个查询头。`feature`、`position` 分别固定特征、位置。`mixed` 的键固定特征、值固定位置。`equal2` 和 `equal4` 储存字节相同。`spread` 是分数改变量的极差，`tv` 是头内注意力的总变差距离。`key_only`、`val_only`、`joint` 的分母都是这个头原来的输出范数。
- `query` 在完整提示的最后一步记录实际漏掉的概率、从未选页上界算出的保证和头输出绝对差除以两倍的最大值向量范数。`pulse` 只在指定层读取一次量化键。`changed` 是本次新写入的键值逐层最大分量差。`tv` 是末行和强制后续各步的词表分布距离。
- `retrieval.txt` 每行一份 JSON。第一行标明软件、设备、固定输入编号。此后按样本列出五个方案。`stored` 是历史及其索引持有的存储字节，含预留行。`allocated` 是转换完成时 PyTorch 新增的活跃分配字节，可能还含输入、分配取整等。`first_peak` 是到首个编号为止的活跃分配增量峰值。`first_difference` 从 1 开始，表示自由生成第一次与完整参照不同的位置。`tv` 来自固定输入，不能拿它的下标当作自由生成步数。

## 比较每头独选、两头共选和索引选页

```sh
python3 state/selection.py
python3 state/competition.py
```

[selection.py](./selection.py) 的输入是[每个头在旧区各页上的概率](../results/state/page_mass.json)和原来的 `diagnose.json`。层号 7、15、23，每层 8 个 KV 组，每组两个查询头。`mass` 的最后一维是 706 个逻辑页，已按全部可见位置归一化。求和一般小于 1，余下的质量属于必读位置。`chosen` 是 `history.choose` 返回的页号。每次选 89 页，先核对索引选择下的 48 份遗漏量，再看[各组结果](../results/state/selection.txt)。修改选择规则时，可把自己的页号另交给 `omitted` 计算遗漏量，保留原始对照。离线最优名单需要看完整分数，不能把它的效果当作低成本索引的性能。

[competition.py](./competition.py) 通过 [compare.replay](../compare.py) 调用教学引擎，取出第 20 章直线时钟、第 152 轮的真实调度输入。用同一个 `choose` 调度函数比较先后顺序和多给一张空闲页的效果，再读取三次 GPU 记录中实际被抢占的轮次与长度。这里改的是一次提案的可用页数，不会把压缩组写入原来的 BF16 页池。[参考结果](../results/state/competition.txt)

## 检查整数打包与页选择

使用 [CPU PyTorch 环境](../README.md)或下文的 GPU 环境。`check.py` 在 CPU 运行。它用标量算术逐个检查一组编码，验证常数组、尺度、字节数、查询变号、跨头分数平移和大量低分位置的反例。[参考输出](../results/state/check.txt)

```sh
python3 state/check.py
```

要试另一种 GQA 选页规则，保留 `history.py` 的输入形状。`choose` 接收每组查询和每页的极值，返回每个 KV 头的逻辑页号。可以改为两个头各选一部分，再按未重复的候选补足预算。比较前检查页号不重复、有效且数量相同。用 `diagnose.py` 观察两头各自漏掉的质量，之后再决定是否值得跑完整生成。原始参照记录请另存。

## 检查 MLA 的两条计算路径

使用 NumPy，参考环境为 Python 3.12、NumPy 1.26.4。`latent.py` 在 CPU 双精度下运行四个头，分别输入 1 行和 8 行。`no_pos`、`new_scale` 和 `mean` 是故意改变位置项、缩放和归一化的对照。后半段用两份真实模型的形状计算 MiB 和百万次乘加。它没有加载 DeepSeek 权重。[参考输出](../results/state/latent.txt)

```sh
python3 state/latent.py
```

## 将 576 维缓存接到引擎的页表

使用 [torch-cpu 环境](../../environments/README.md)，已在 PyTorch 2.7.1+cpu 上核验。默认生成合成输入，直接运行 `python3 state/mla_pages.py`。共用模型课的 `mla.py` 和 `lite.py` 已包含在推理实验包中。脚本只离线读权重，后面的 `--fetch` 是可选的单独下载步骤。

[mla_pages.py](./mla_pages.py) 把 29 行和新增 8 行交给 [Pool](../engine/pages.py) 分配，更新页表后，用 [read_pages](../engine/latent.py) 读出末 8 行的加权潜向量。表中 `visits` 按每个查询块和头组逐页计数，`rows_read` 排除尾页无效行，最后两列记单个分数块和累加向量的最大元素数。对照连续缓存、实际分块、故意传错值步长和迁移尾页四条路径。可以先改用 `rows=3, heads=5`，推算最后一块有几行几个头，再看程序的断言。[合成输入结果](../results/state/mla_pages.txt)

下面是可选的 [DeepSeek-V2-Lite 首层实验](https://jnfkdsn.github.io/blog/book/courses/language-models/history/lite.html)。需要固定版本的三个 BF16 权重片段，请按上游许可使用。已有模型课的 `v2-*.bin` 可以把 `LITE` 指向相应目录，跳过第二行。否则由 `lite.py` 尝试 HTTP Range 下载并校验，约 26.32 MiB。

```sh
LITE="$HOME/.cache/lm-v2-lite"
python3 ../language-models/history/lite.py --dir "$LITE" --fetch
python3 state/mla_pages.py --lite "$LITE"
```

沿用编号 `3 1 4 1 5 9 2 6`，循环后取前 37 行。按模型课相同的首层归一化、位置旋转和注意力尺度，比较 16 个头的读出，截止于各头值投影。没有运行后面的输出投影、模型其余层或 GPU 内核。[首层结果](../results/state/mla_lite.txt)

## 在本机用 Qwen3-1.7B 重新采集

使用[前几章同一套 Qwen3 GPU 环境和权重](../README.md)。需要 Python 3.12、PyTorch 2.9.0+cu126、Transformers 5.5.3，支持 BF16 和 Flash SDPA 的 NVIDIA GPU。参考设备为 RTX 4060 Laptop GPU。设置 `Q3` 为已有模型目录，保持 [7 个文件的校验值](../cases/qwen3.txt)。模型本身约占 3.21 GiB。另留至少约 2.7 GiB 给最长样本的连续历史、转换和临时空间。预检按本进程实际空闲量执行。请在没有其他重负载的设备上计时。

下载[固定版本的原版 LongBench](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)的 `data.zip`，设置 `LB` 为它的本地完整路径。文件 SHA-256 为 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`。程序只读取归档中的 `data/passage_retrieval_en.jsonl`。实验包不分发原文或权重，程序不会自行联网。

```sh
mkdir -p runs
python3 state/prompts.py "$Q3" "$LB" > runs/census.json
python3 state/diagnose.py "$Q3" "$LB" > runs/diagnose.json
python3 state/selection.py --capture "$Q3" "$LB" > runs/page_mass.json
python3 state/selection.py --pages runs/page_mass.json --heads runs/diagnose.json
python3 state/collect.py "$Q3" "$LB" > runs/retrieval.txt
python3 state/read.py --heads runs/diagnose.json --task runs/retrieval.txt
```

`prompts.py` 从 0 开始按文件顺序列出每个输入的长度与编号序列摘要。摘要是紧凑 JSON 整数数组的 UTF-8 字节的 SHA-256。按长度在 12,000 和 14,000 处分段，每段取最早四条，与 [cases.json](./cases.json) 逐条对照。沿用[任务模板与评分定义](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench)，再用 Qwen3 单轮用户模板并关闭思考。不截断。只取这一个任务的 12 条，不能作为整个 LongBench 的成绩。

`diagnose.py` 只用样本 0。先固定前 4,096 行中的最后一次查询，改变分组轴与位宽。再换到完整输入的末行，测选页和一次扰动。`selection.py --capture` 单独重做样本 0 的完整末行查询。原来的诊断只存储入选后的总遗漏量，无法从中恢复每一页的真实概率。若改了设备或执行路径，请用同一环境重新采集两份记录再比较。`collect.py` 每个样本顺序执行五种方案，轮换谁先运行。可加 `--limit 1` 只运行首条。每种方案都从空历史重新开始。测试前先用 1,025 个位置各预热一次。加载、分词及预热不计入首项时间。

五种方案使用同一份分块预填充和一个 `Forward`，每块最多 512 行。留出提示末行，前缀计算完再产生本轮所需的存储。`full` 直接使用 BF16。`two`、`four` 打包旧区，逐层解码出 BF16 供注意力算子读取。`select` 按页索引选取，`tail` 只保留等长的近期页。后两种在前两层仍完整读取。各层预留 32 行，包括提示末行。强制输入的行在自由生成前会被依次覆盖，读取上限停在当前行。

这里有意把生成与计时分开。首项计到取得首个贪心编号为止。随后用同一串五个编号测每个输入的平均模型执行时间，只在整段两端同步。自由生成沿用第一步，之后由自己的输出决定新输入，到终止编号或第 32 项停止。返回的数字列表用来复核任务得分。首项、固定段和任务得分分别回答不同的问题。

## 检查第 8 号样本的目标段与等容量换页

这是看过主实验后增加的诊断，单列在[换页结果](../results/state/exchange.json)中。`locate.py` 只需原分词器、本地数据和 CPU。`exchange.py` 需要同一套 GPU 环境，重做六次完整预填充。每次保持目标段、原有的位置旋转和保留行数，只交换第 3 到 28 层的指定行。位置区间为左闭右开。

```sh
python3 state/locate.py "$Q3" "$LB"
python3 state/exchange.py "$Q3" "$LB" > runs/exchange.json
python3 state/read.py --exchange runs/exchange.json
```

将 `replaced` 行从近期区开头换成从 `taken_from` 起的旧行，`stored` 需保持不变。解释结果时别忽略题目开头的文字与位置可能同时改变。若要检验对其他段落位置是否有效，应事先固定规则，再另取材料。
