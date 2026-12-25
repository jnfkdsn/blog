# 投机解码的分布、提交和验证预算

[第 37–45 章](https://jnfkdsn.github.io/blog/book/courses/inference-systems/speculation/overlap.html) · [推理工程](../README.md) · [实验环境](../../environments/README.md)

从完整实验包的 `examples/inference-systems/` 运行。保留同级的 `shared` 和 `environments`，启用 Python 断言。程序只用本地文件，下载包不带模型权重。每组可以独立运行。

## 先用 CPU 核对一份 GPU 结果

```bash
python3 speculation/timing.py
python3 speculation/overlap.py
```

这两项只需标准库。先看[真实逐轮记录](../results/speculation/pair.json)里 `cases["0"]["model3"]`。六次验证每次接受三项，另有一项额外输出。换成 `cases["1"]`，逐轮看第一次不匹配发生在哪里。[计时程序](./timing.py)独立重建每轮合法的输出、结束原因和有效长度，按最长和最近两条准则独立重建历史提议，再和逐词输出逐位置对照。`first_diff` 比较组内基线，从零开始，`None` 表示整条相同。末尾的 `cross batch` 则沿同一策略比较单请求和混批的首处分歧。`unused` 数预测未被采用的行，`uncommitted_kv` 数没留下的候选输入。注意最后一轮。

[汇总](../results/speculation/timing.txt)取五次解码的时间中位数，显示该次运行的三个分段。`samples` 每行依次为准备与预填充、解码、活跃张量峰值、起草、验证、提交。时间单位微秒，峰值为字节，段间控制开销也在解码总量里。另一项[概率实验](./overlap.py)从[四个前缀的原始分数](../results/speculation/proposers.json)重算 top-8 分布，用[重合质量](../results/speculation/overlap.txt)估计单步随机验证的接受率。双模型计时本身用贪心解码。

## 检查单步校正、整条路径和行预算

```bash
python3 speculation/laws.py
python3 speculation/choices.py
python3 speculation/selection.py
python3 speculation/budget.py
```

以上也只需标准库。

- [laws](./laws.py) 用有理数核对单步分布、条件转移、随机数复用与错误路径，再实际调用[验证器](../engine/speculative.py)，对照含 EOS 和长度上限的十种结果。[记录](../results/speculation/laws.txt)
- [choices](./choices.py) 枚举同一父节点下不放回的两次尝试。另有多种拼法、两个预测头、Markov 修正和整块配对的独立算例。[记录](../results/speculation/choices.txt)
- [selection](./selection.py) 穷举合法子树和目标路径，对比包含 EOS 的覆盖长度和新增输出，计算估错分支权重的损失，再把独立命中与接受分开。[记录](../results/speculation/selection.txt)
- [budget](./budget.py) 核对固定总行数与整批选档，再只给一条请求的验证行加价。改动成本前可先预测是否还会选同一档。最后的反例用两项提议说明事后选择的概率偏差。[记录](../results/speculation/budget.txt)

[上游对照](../results/speculation/upstream.txt)另取 [DeepInfer 5393484](https://github.com/deepseek-ai/DeepInfer/tree/5393484725695547dbe5e84f28688ea5b11ea762)，在 CPU 用固定输入调用 `mtp_varlen.hpp` 的单实例调度和 `schedule_mtp_varlen.py` 的 PyTorch 参考函数。上半段为两条请求和四组曲线或置信变化，下半段为包括换序、新请求、填充槽的参考函数记录。上游环境和作者的隔离驱动不属于下载包，`budget.py` 不依赖它们。成本均为算例。

## 让下一次查询实际读回缓存

在 `torch-cpu` 环境（记录用 PyTorch 2.7.1+cpu）运行以下程序。

```bash
python3 speculation/rounds.py
python3 speculation/recovery.py
python3 speculation/tree.py
```

[recovery](./recovery.py) 在已缓存长度 0、2、3 下，分别让前向、参照对比和验证失败。另让草稿迭代到一半中断，再用一次性迭代器重试。按[十二次记录](../results/speculation/recovery.txt)核对页表引用和空闲页数能否恢复，同一请求能否重试，旧完成能否误收新页，再检查下一次读取。程序在同步 CPU 上运行。异步设备需要另外确认最后一次访问完成。

[rounds](./rounds.py) 复用第 28–31 章的页池与两层模型。先比较两个都交付 29、17 却有不同有效长度的请求，再看随机验证六轮中的待输入词。`Session.check` 比较逐层历史和下一行，最后一次尝试还会在途取消并重开同名请求。[记录](../results/speculation/rounds.txt)

[tree](./tree.py) 为六个位置并行前向，逐路径独立前向作为参照。关闭兄弟隔离或按物理偏移编位置时，先观察哪一行出错。恢复掩码后，再比较收集选中分支和直接截取前几行。[记录](../results/speculation/tree.txt)

## 重新采集 Qwen3 和 Qwen3.5

将 `Q3`、`SMALL`、`Q35` 分别设为三份本地模型目录。

| 变量 | 固定版本与所需文件 |
|---|---|
| Q3 | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)，见[摘要](../cases/qwen3.txt) |
| SMALL | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，模型配置、生成配置、两份 tokenizer JSON、单个 model.safetensors |
| Q35 | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)，仅比较分词时只需 tokenizer.json，混合状态实验用[完整文件](../recovery/README.md) |

第一条只依赖 tokenizers 和两份 tokenizer.json，可在 CPU [重现分词边界](../results/speculation/boundaries.txt)。其余采集使用 `qwen3-gpu`，本次为 Python 3.12、PyTorch 2.9.0+cu126、Transformers 5.5.3，支持 BF16 与 SDPA Flash 的 RTX 4060 Laptop GPU。两套 Qwen3 权重需要同时常驻，本次合计参数 4633249792 字节，还需给 KV、临时张量和 CUDA 留空间。程序核对词表、特殊编号和权重，余量不足时停止。不要并发启动这两个采集进程。

```bash
python3 speculation/boundaries.py "$Q3" "$Q35"
HF_HUB_OFFLINE=1 python3 speculation/proposers.py "$Q3" "$SMALL" "$Q35" > local-heads.json
python3 speculation/overlap.py local-heads.json
HF_HUB_OFFLINE=1 python3 speculation/pair.py "$Q3" "$SMALL" > local-pair.json
python3 speculation/timing.py local-pair.json
```

[计时循环](./pair.py)对每个组合先预热一遍，再轮转四种方法各测五次。每条固定提示最多生成 24 项，两个结束编号都生效。单请求和同时提交的四条请求分开报告。计时含各段同步和主机控制，不含加载模型、分词或网络。若发现不同策略的首次分歧，先定位对应行，分开描述输出和耗时。基线也常驻草稿权重。设备、系统负载与内核版本都能改变时间。

## 重放跨批次的第五个词元

[固定前缀重放](./prefix.py)使用原始 pair.json，分别改变预填充、前几轮解码与最后一次调用的批次成员。沿用 `qwen3-gpu`，只加载目标权重。两种策略各有八种组合。`000` 代表山谷提示始终单独计算，`100` 只让它与另三条一起预填充。分数和 KV 均与同策略的 `000` 逐元素比较。见[设备记录](../results/speculation/prefix.json)。`prefill_kv_differences` 和 `added_kv_differences` 的数组下标为层索引，值是相应时间段内 K、V 合计有多少标量不同。

```bash
HF_HUB_OFFLINE=1 python3 speculation/prefix.py "$Q3" > local-prefix.json
```

## 混合模型的恢复

最后单独切换到 `lm-hf581` 环境（Transformers 5.8.1，原生 PyTorch 路径）。[混合状态实验](./hybrid.py)沿用第 25 章的加载和快照，起点 32 项，固定每次调用边界，检查替代词写入后的全部层与输出。对照[设备记录](../results/speculation/hybrid.json)。CPU 也可用 `cpu` 替代 `cuda`，不同设备选出的编号可能变化。

```bash
HF_HUB_OFFLINE=1 python3 speculation/hybrid.py "$Q35" cuda
```

## 第 42 章的特征实验

另用 `torch-cpu` 运行 `python3 speculation/features.py`。程序对冻结的两层教学模型拟合三种线性预测器，在相同的 32 条一步和 1024 条两步分支上比较[分数与实际提议](../results/speculation/features.txt)。训练只使用不以测试输入开头的随机前缀。观察把目标特征换成草稿自己预测的表示时，哪些结果完全不受影响。该实验只分离输入条件，不使用 Medusa 或 EAGLE 的训练权重。
