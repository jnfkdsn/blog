# 第 28–31 章　异步调度、迟到写入与执行记录

[课程入口](https://jnfkdsn.github.io/blog/book/courses/inference-systems/inflight/dependencies.html) · [返回推理工程](../README.md) · [实验环境](../../environments/README.md)

在 `examples/inference-systems` 下运行。三组实验各控制一种顺序，结果分别放在 `results/inflight/` 里。

## 标准库复算

```sh
python3 inflight/orders.py
python3 inflight/ledger.py
python3 inflight/replay.py
```

[orders](./orders.py) 给出 O 旧写入、H 旧通知、R 授权、N 新写入、D 读取的十种顺序。后两列分别记读取值和最终值，drain 表示 O 先于 R。末尾三行对应第 28 章的主机与设备时间线。[结果](../results/inflight/orders.txt)

[ledger](./ledger.py) 独立重放单页的发起、撤销和完成。它把授权理解为可以立即访问。两次读的完成可以交换，少一次、多一次和过早授权分别返回不同的诊断。[结果](../results/inflight/ledger.txt)

[replay](./replay.py) 先交换两条请求取随机数的次序，再读取[采集记录](../results/inflight/device.json)。比较行序与批量，重算分叉阈值，核对它所在的两个词元区间与固定目标的概率比。区间端点来自设备记录，没有从文件恢复整个词表。末行的 TV 与共用均匀数时的分歧概率来自三项小分布。[结果](../results/inflight/replay.txt)

## CPU 实际前向

```sh
python3 inflight/window.py
python3 inflight/evidence.py
python3 inflight/evidence.py --reveal
```

沿用 torch-cpu、PyTorch 2.7.1+cpu、单线程双精度。无需额外下载权重。[window](./window.py) 将 [Window](../engine/inflight.py) 接到原有 [Pool](../engine/pages.py) 和 [两层混批前向](../engine/mini.py)。先预排续写，再更改通知顺序。每次按实际页槽取 KV，逐请求核对完整前向。可以改变页数和取消点，先预测下一次能否分配。程序刻意把预留失败的回滚也放进第二轮对照。[原定五页的结果](../results/inflight/window.txt)

[evidence](./evidence.py) 默认只显示编号。先判断如何区分五条记录，再加 `--reveal`。先按绝对容差 1e-12、相对容差 0 逐元素验收，显示时取九位有效数字。比较记录 0 和 4，可以看到舍入与判定顺序为什么重要。[详细结果](../results/inflight/evidence.txt)

## Qwen3-1.7B 与 CUDA 事件

采用已有 qwen3-gpu 环境与[模型校验表](../cases/qwen3.txt)，设置 `Q3` 为本地固定权重目录。记录使用 RTX 4060 Laptop GPU、PyTorch 2.9.0+cu126、Transformers 5.5.3。路径中有 BF16、Flash SDPA，普通工作不依赖 FlashInfer。

```sh
HF_HUB_OFFLINE=1 python3 inflight/device.py "$Q3" --scores scores-local.json > device-local.json
```

[程序](./device.py)的 exchange 提前构造两份调用，第二份在设备上按请求重排输入。reuse 给独立实验张量施加三种确定的顺序，故意绕过正常回收约束的两条路径只在本进程的一页内改写 KV。旧写用一次延后复制表示，流间依赖由事件控制，安全路径在旧写后等待再授权。只检验完整前缀和后继查询，不测并发故障率。study 在同一设备上比较批量和行序，若没有找到累积概率差异，split 为空。抽样边界由当次分数决定，不能要求不同硬件精确复现某个编号。

可选的 `--scores` 另存单条与八条混批时 A 的完整末行。两行共用同一份精确值表 `values`，`solo` 和 `eight` 各按编号顺序每 128 项分组，元素为值表下标。CPU 上运行 `python3 decoding/sensitivity.py` 可复算[两份存档](../results/inflight/scores.json)中的分歧概率和截断结果。程序还会核对本课设备摘要的输入、区间和 TV。若重新采集同一组实验，运行 `python3 decoding/sensitivity.py scores-local.json device-local.json`。阈值没有落在两项首选概率之间时，程序仍打印各档实测结果，略过依赖这项条件的下界。

同步 `serve.py` 仍可作为对照。Window 允许不同请求在多批工作中分开提交，每个世代最多一份未确认草稿。这里没有把 CPU 的控制次序、Qwen3 的设备事件和在线服务合成一个多流服务基准。

## 可以从哪些问题继续研究

一页还被旧批次使用时，等待、暂时隔离这一页、另给新请求分配一页，都可能保证安全。在哪些到达模式和取消时机下，三种做法的代价会有明显差别？可以从第 29 章的事件顺序出发，自行选择负载和比较尺度。

第 30 章只保存了一个位置的两行分数。若改变输入、批量或采样规则，哪些差异会消失，哪些会被放大？可以从自己的样本中提出假设。根据同一份数据选出的阈值，还需要另取样本才能判断它的代表性。
