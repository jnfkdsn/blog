# 分布式推理系统 · 从两进程生成到跨阶段交接

[第 1–32 章](https://jnfkdsn.github.io/blog/book/courses/distributed-inference/) · [前六个专题实验包](https://jnfkdsn.github.io/blog/examples/labs/distributed-inference.zip)

解压后进入 `examples/distributed-inference`。第 6–10 章可以直接从[通信实验](#从输入字节到等待时间)开始，第 11–15 章见[多批次的持续解码](#多批次的持续解码)，第 16–21 章见[长上下文与历史重分片](#长上下文与历史重分片)，第 22–27 章见[专家并行](#专家并行中的动态工作量)，第 28–32 章见[跨阶段交接](#跨阶段交接)。所有采集都写到新的输出目录，已有目录不会被覆盖。保留 Python 的断言检查。随包只有程序和可读记录，没有模型、个人输入、二进制张量或本地环境。

## 回读一条真实续写

Python 3.10 或更高版本，仅用标准库。在没有多卡、也没有安装框架的环境中可以直接运行。

```bash
python3 read.py
python3 read.py fixture --layer 0
python3 read.py heads --layer 0
python3 read.py all
python3 check_records.py
python3 capacity.py
```

默认读取 `results/qwen.json`。先看 `free` 中实际送回的编号。前缀从 27 项增长到 30 项，依次选出 576、3538、702、264。`fixed` 每次输入独算参照上一步的选择。`gap` 来自完整参照词表，`error` 是完整词表最大绝对 logit 差，`TV` 是总变差。指定 `--layer` 显示该层两片键值、注意力残差和整个块输出的相对二范数误差。两种残差输出均报告两侧较大值。`heads` 翻转了第一层一侧的旧头，第二轮 TV 约为 0.034，而四次选词都没有变。

回读程序检查输入和词元编号范围，核对每轮两份候选、选中编号、调用次数和字节。对现有连续切分，它核对 `channels` 是否精确覆盖约定的两个半开区间。若在实践中改为逐层非连续分片，须相应更换这项检查。若首层的分配数量也有变化，`first_down` 中的 `cut` 和 `width - cut` 也要与首层的实际分工对应。小模型还逐项比对第一层末行的残差副本，按实际选择的正常、漏归约或重复残差分支重算两侧加法。

`check_records.py` 先读正常记录，再在内存中分别制造错误。包括秩 1 的残差被改写、通道重叠或缺口、槽号错误、双方同时退回旧位置或重用操作序号、局部贡献改动相互抵消。第 11 章还能试验残差和归约出错但总和不变，第 13、14 章能查出缓存相对误差越界和阻塞归约在对端进入前就已返回，第 21 章能试验故障提前出现、编号越界、TV 互相矛盾、写到相邻槽和发送方向错置。各次应报告 `rejected` 并指出相应字段。它检验回读能否发现这些错误，不会改写磁盘记录。保留 Python 的断言，勿使用 `-O`。

层误差与全词表距离取自采集时的逐项比较。要独立重算距离，需要运行下方的完整采集。`capacity.py` 另用假设的四卡预算推算页数，和本机内存无关。

## 运行两个 CPU 进程

实测 Linux x86-64，Python 3.12.4。另建虚拟环境，避免与其他课程的 CUDA、vLLM 依赖混装。只在本机的回环地址通信，需允许本机进程互联。使用可写的本地临时目录和输出目录。无需分布式作业启动器。

```bash
python3.12 -m venv "$HOME/.venvs/replica-cpu"
source "$HOME/.venvs/replica-cpu/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu
python -m pip install numpy==2.3.5
python ../environments/check.py --profile replica-cpu
python layouts.py
python run.py --out runs/small
python read.py runs/small/result.json --layer 0
```

`layouts.py` 用整数检查 DTensor 的部分和、复制、按维分片、空片和词表并列。结果对应 `results/layout.json`。`run.py` 的小模型为固定种子 731 的两层随机权重。提示 8、12、5，四次选择为 5、16、6、10。这个例子方便对照 `free0.json` 和 `free1.json` 中的 `first_down`，没有自然语言任务含义。

```bash
python run.py --out runs/only --generate-only
python run.py --out runs/split --cut 5 --ids 0,16,9,11,8
python run.py --out runs/skip --fault skip
python run.py --out runs/residual --fault residual
python read.py runs/residual/result.json --layer 0
```

`--cut` 同时调整各层门控、上投影和下投影的连续分界，默认等分。用 `--ids` 指定逗号分隔的合法词元编号。小模型有效范围 0–16。`skip` 让两边同时跳过第 0 层前馈归约，`residual` 让两边先加一次残差再求和。它们是受控的错误分支，运行成功代表记录完整，不能据此判定模型正确。默认每个工作者使用两个计算线程，可自行设置 `OMP_NUM_THREADS` 和 `MKL_NUM_THREADS`。

## 运行完整的 Qwen3-0.6B

仍用上面的 CPU 环境。实测用 [Qwen3-0.6B 的固定快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，单个 BF16 权重文件约 1.50 GB。本次两名工作者各自的 Linux RSS 峰值约 2.5 GiB，随后另起独算进程，建议使用有充足余量的主机。默认四步诊断会留下约 94 MiB 张量记录。想先看生成可以用 `--generate-only`。

```bash
python -m pip install safetensors==0.8.0 transformers==5.27.1 tokenizers==0.23.3
python ../environments/check.py --profile replica-qwen
export MODEL="$HOME/models/qwen3-0.6b"
```

如果已经有快照，把 `MODEL` 改为对应目录即可。需要下载时，在能访问 Hugging Face 的环境中单独运行下面的命令。运行课程程序时只读本机文件。

```bash
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$MODEL" --include "*.json" --include "model.safetensors"
```

本次 `model.safetensors` 的 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。`run.py` 保存示例文本和编号，独算时另用分词器校对。没有额外 BOS、模板或随机采样。

```bash
python run.py --model "$MODEL" --out runs/qwen
python run.py --model "$MODEL" --out runs/heads --fault heads
python read.py runs/qwen/result.json --layer 27
python read.py runs/heads/result.json --layer 0
```

先由 `worker.py` 加载 `weights.py` 中指定的本地权重，用 `engine.py` 完成自由生成。只有秩 0 追加 `stream.jsonl`。`heads` 在第一次选择之后只翻转秩 1 第 0 层的旧头。`--generate-only` 在这次双进程运行之后结束。

默认继续运行 `reference.py`。小模型使用完整矩阵、复数旋转和 SDPA，大模型使用 Transformers eager。每次独算都重算完整前缀。接着从空缓存重新启动一对工作者，按 `teacher.json` 的前缀做固定输入比较。最后 `compare.py` 从 `ref-*.pt` 和 `rank*-*.pt` 重建完整比较，写入 `audit.json`。可用 `python compare.py runs/qwen` 重新计算。全词表仅在离线诊断中拼接。随包 `results/*.json` 保存的是这些运行的 `result.json`，省去了中间张量。不同构建、线程数和平台会影响末位数值。

## 使用范围

`run.py` 只处理一个请求，最多 128 个输入编号，固定选择 1–16 次，默认 4 次，不遇 EOS 提前停止。限定两个工作者、一维 TP、无滑窗、无量化、非空词表分片、连续追加。`sum_input_bytes` 只统计每秩求和的输入，不含候选和链路开销。`rss_peak_kib` 是装载前、装载后、模型执行结束时的进程累计峰值。`one_cat_bytes` 是单层追加时输入和输出张量的合计字节。页池和四卡容量均为分析算例。

若本机报 Gloo 初始化超时，先看两个工作者中最早的异常、模型目录和回环接口。Linux 默认 `GLOO_SOCKET_IFNAME=lo`。程序有 60 秒组超时和 240 秒工作进程对超时，`layouts.py` 组超时为 45 秒。慢速存储上可在启动程序中调整等待上限，重试请使用新目录。

## 从输入字节到等待时间

读完第 6–10 章的任一小节，都可以在同一个 `examples/distributed-inference` 目录按文件回读。以下命令只需要 Python 3.10+ 标准库。

```bash
python3 collectives/read.py blocks
python3 collectives/read.py ring-qwen
python3 collectives/paths.py
python3 collectives/fabric.py
python3 collectives/chunks.py --chunks 2
python3 collectives/read.py streams
python3 collectives/read.py intervals
python3 collectives/read.py wait
python3 collectives/read.py rows
```

省略 `collectives/read.py` 的选项会回读基线的六份记录。`blocks` 对照收发双方和每一步的来源，`ring-qwen` 汇总实际提交的块。

`paths.py` 用两秩环记录估算 57 次求和的启动与传输时间，再按给定通信图比较两种放置和词元返回。`fabric.py` 展开两条跨机消息的每条有向边，星号标出达到最大时间下界的边。两份脚本的时间均为条件推算。

`chunks.py` 保持计算量和净载荷不变，分别用两个和一个源端输出槽推算时间线。对齐第二块的开算、发送和消费，查清等待在哪一步缩短。把 `--chunks` 改成 3，比较两张时间线的变化。末行还给出 1–16 块中各自的最优切分。这里的微秒来自给定服务时间。

`streams` 逐对重算单卡耗时差，列出有重叠却更慢、节省超过交集的样本编号。`intervals` 展示公开轨迹的摘要。

`wait` 核对计划、调用先后与结果，另查迟到、提前退出各自的事件和每次求和的输入。耗时和错误描述可能随机器变化。`rows` 独立重建三轮计划，逐次核对组内序号、行序、本地槽、贡献与输出。序号 3 的故意错行应当精确复现。换了工作负载，需要一起提供新的独立计划。所有 JSON 均在 `collectives/results/`。

### 运行四秩环、变长交换和两组错序

先按上面的 CPU 环境安装。在同一台 Linux 主机启动真实 Gloo 进程，不占 GPU。输入、输出都在本地。每条采集命令指定一个不存在的新目录。

```bash
python collectives/experiment.py all --out runs/exchange
python collectives/read.py blocks --file runs/exchange/blocks.json
python collectives/read.py rows --file runs/exchange/rows.json
python collectives/read.py wait --file runs/exchange/wait.json
python run.py --reduction ring --out runs/tiny-ring
python read.py runs/tiny-ring/result.json
```

`all` 也可以换成 `blocks`（四进程）、`rows`（双进程）或 `wait`（先后四对进程）。前两项用整数检查通信语义，包含一次故意错行的结果。最后一项包含一次等待环和一侧提前离开。两边均在受控子进程中，子组超时 4 秒，默认组 25 秒，父进程对每次独立运行另限 90 秒。`cycle` 预期两边报错，`leave` 预期一边报错，`restart` 在新组上应能得到 3 和 21。症状文字和计时可能不同。现场错误保存在对应的 `jsonl`，分享前注意移除本机路径等信息。若要测试自己的修改，保留超时并另起新进程。

有上述本地权重时可以再跑完整模型。`--reduction ring` 只替换逐层和嵌入的求和，选词仍用同一套候选收集。`ring_messages`、`ring_bytes` 按当前进程单向提交的点对点发送统计，包含填充，未计底层协议。

```bash
python run.py --reduction ring --model "$MODEL" --out runs/full-ring
python read.py runs/full-ring/result.json --layer 27
python collectives/read.py ring-qwen --file runs/full-ring/result.json
```

保持模型、提示和采样规则相同，再启用第 6 章的末行裁剪。

```bash
python run.py --reduction ring --model "$MODEL" --last-only --out runs/last-ring
python collectives/read.py ring-qwen --file runs/last-ring/result.json
python collectives/last.py runs/full-ring runs/last-ring
```

最后一条命令使用自己的两份固定前缀运行记录，逐层比较完整键值，并报告两种实现之间的词表分数差。`--last-only` 只裁剪末层的查询及后续输出，保持原来的绝对位置编号。与独算比较时，最后一层的两项残差只查末行。随包的 `collectives/results/tail-qwen.json` 与 `last.json` 分别保留裁剪执行结果和两种实现的对比。无需权重时可对两次小模型使用相同选项进行比较，去掉两处 `--model "$MODEL"`。

### 可选的单卡计时和原始公开轨迹

本机单卡实验另用 Python 3.12、PyTorch 2.14.0+cu130、RTX 4060 Laptop GPU。在已有可用的 CUDA 环境中运行，无需改动上面的 CPU 环境。程序会分配矩阵和页锁定内存，先确认有足够资源。预热后采集 30 对串行与并发执行。用预先准备的独立输入检查回传和计算，只比较本次运行内的差值，不能从中推算跨 GPU 性能。

```bash
python collectives/streams.py --out pair.json
python collectives/read.py streams --file pair.json
```

[DeepSeek 公开推理轨迹](https://github.com/deepseek-ai/profile-data/tree/449602428a1b023acb8a505d4f34fef536535db6)的原文件不随包分发。如需从原始事件复算，两份文件共约 22 MB。以下网络步骤只做下载，分析仅需标准库。第二次执行前改用新目录，或直接复用已有文件。

```bash
mkdir trace-src
base=https://raw.githubusercontent.com/deepseek-ai/profile-data/449602428a1b023acb8a505d4f34fef536535db6
curl -fL "$base/prefill.json" -o trace-src/prefill.json
curl -fL "$base/decode.json" -o trace-src/decode.json
python3 collectives/intervals.py trace-src
```

`intervals.py` 校验固定文件的 SHA-256，统计秩 0 可观察到的本地事件和区间。`sample` 中每行为相对起点、终点、类别与流号，时间单位微秒。`same_stream_detail` 的每一对记录按端点、矩阵乘排列，每条给出相对起止时刻、上下文、流号和关联编号。它们没有给出远端事件，也没有关闭重叠的对照运行。

## 多批次的持续解码

第 11–15 章仍在 `examples/distributed-inference` 目录下运行。只需标准库就能查看随包的 CPU 记录和时间模型。

```bash
python3 decode/read.py
python3 decode/schedule.py --chains 3
python3 decode/schedule.py --rounds 3 1
python3 decode/schedule.py --pages 58 --budgets 734 802
python3 decode/plans.py
python3 decode/plans.py --chains 2
```

`decode/read.py` 检查 `results` 下的双进程协议、两层小模型、Qwen3 的四进程记录及同一模型换组后的结果。这里的 `results` 位于 `decode` 下。先跟着 B 从 8886 读到 11864、646。每对方括号是一个 TP 组从零开始、左闭右开的调用区间。`seq` 是正常分支，`repair_seq` 是故障后补算的分支。`dense_tv` 逐行列出正常分支与独算的 TV。`row_sum_error` 比较故障当轮两行残差的 FP32 总和，`stage_bytes` 只计常驻权重和运行结束时的 KV。`comparisons` 中的 `key` 和 `value` 只看后级第一层**本轮新增**的向量。`first` 是本轮和正常前向比较时首次不等的记录，`peak` 是该记录的最大绝对分量差。全词表 TV 及逐层误差在采集时计算，重新计算要运行下方的四进程实验。

`decode/schedule.py` 给出三项资源和一条固定延迟的返回路径，`--chains` 可设为 1–8。每条独立链按就绪时刻继续，另有手工构造的部分接受、成对延迟分布、每级预算和两机切口。该程序的时间、八卡拓扑、页池和草稿分支均为给定条件下的推算。

`--rounds` 给出两个副本还需等几轮才有空位，比较本地命中、异地重算、排队后取回与提前取回四个首词时刻。`--pages` 指定两级都要容纳的逻辑页数，`--budgets` 依次给出首级和末级每秩的 MiB 预算。程序先反推所有可行切点，再用 27 种切分逐项核对。保持总预算不变，试试 `768 768` 和 `733 803`。表中的 `None` 表示权重已放不下，0 表示放下权重但放不下一整页。

`decode/plans.py` 对同一批请求比较四种八卡排法。A、B、C、D 分别为两份两级 TP2、两份单级 TP4、一份两级 TP4、四份单级 TP2。`GiB` 两项为单卡权重和缓存预留，`bytes` 为每微批全组 TP 归约、跨级正向和反馈的发送量。给定时间以 0.25 毫秒为一格，输出统一转为毫秒。`loop` 不含排队，`period` 是每副本平均启动间隔，`gap` 是同一条链连续两次返回的间隔。`together` 和 `apart` 分别让首级 TP 成员的额外耗时重合与错开。每个副本按相同的周期运行，逐链求相邻返回间隔，比较最后两个百批窗口逐项相等后输出最后一个窗口的直方图。它只用于推算给定时长下的选择。

### 用两个进程对照三种通信分工

按[CPU 环境](#运行两个-cpu-进程)安装 PyTorch 2.14.0+cpu。小实验不需要权重。以下程序要求 Linux 本机回环、独立进程和可写目录。每次指定新的 `--out` 目录，保留断言。

```bash
python decode/protocols.py --out runs/pair
python3 decode/read.py runs/pair
```

- 让五个有效位置占八行，请求 C 横跨两个分片。`sequence.before_norm` 中两秩各有五行 `part`，按本地拥有的有效行保存 `reduced`、`residual` 和 `u`。先按行号核对局部贡献、分行归约、残差和相加结果，再比较收齐的五行 `rows` 以及池化结果。`collinear` 另用成比例的向量在本地模拟四种错误，列出相对正常归一化输出的最大分量绝对差。
- 在两个请求、八个编号上分别跑局部前二、一个均匀数的分片抽样、目标对数概率、按请求交换完整词表。固定内部坐标，不用统计频率代替概率推导。
- 一侧没有本地请求，仍然收两行并送回。桶大小只是两侧按相同规则算出的假设规格，实际使用变长交换。回读时用标准库重算五行的归一化与池化，检查两侧行数、采样分布、专家返回值及到达记录。最后的四次阻塞归约单独计时，同机时钟下两边的调用区间必须相交。睡眠只为制造先后，同机单调时钟的数值每次都会变化。

### 用四个进程执行完整前向

```bash
python decode/pipeline.py --out runs/pipe
python3 decode/read.py runs/pipe/result.json
python decode/pipeline.py --layout striped --out runs/other
```

默认两层模型，前一级为 0、1，后一级为 2、3。`striped` 改成 0、2 和 1、3。每一级内部轮流做分行归约与归一化后的收集，级间只传本片残差和共同表头。两批分别发送后才等待本轮反馈。A 的结果被丢弃，B 继续，C 加入，另一批 D、E 不变。`peak_pending` 统计持有的反馈操作数，包含已完成但还没有收尾的操作。两名首级进程各自保有一份相同的逻辑交付记录，不对外发送。

若要换成 28 层 Qwen3，先准备[同一固定权重和额外依赖](#运行完整的-qwen3-06b)。选用能容纳四个 PyTorch 工作进程和后续单进程独算的主机，本次在 15 GiB 内存的 Linux 环境运行。每个 Qwen3 输出目录另有约 38 MiB 的张量记录。

```bash
python decode/pipeline.py --model "$MODEL" --out runs/full
python decode/pipeline.py --model "$MODEL" --layout striped --out runs/full-other
python3 decode/read.py runs/full/result.json
```

`pipeline.py` 的 `initial` 指定所有起始编号，A 沿用最初 27 项提示，再拼上四个已生成编号和两个指定输入。B 取提示的前七项。预填充先处理 A 的 32 项和 B 的 6 项，随后的两个微批各有两行。`plan` 从第 10 章读取甲批的三轮计划。每次运行包含三条分支。

1. `clean` 独立生成。采样用全局最高分及并列时最小编号。
2. `swap` 在第 1 轮甲批最后一次前级归约前交换一个进程的两行贡献。下一轮固定使用正常路径的词元。这个分支刻意绕过语义行检查，用于研究已发生的错误。
3. `repair` 注入同样的错误，随后裁掉 B、C 受影响的位置，从合法前缀补算。补算不选词、不交付。两个故障分支只记录实际选择，不把诊断结果当成新的回复。

`stage.py` 承担前向，每次调用只处理给定的一段层。`stage0-0.pt` 等四个文件仅保存在自己的输出目录。进程退出后 `audit.py` 才读取它们，逐层拼接、核对各级进度与反馈，在 12 个输入位置上各自与单进程独算比较。`independent` 分别报告最大 logit 绝对差、最大 TV、逐行隐藏向量和当次追加 KV 的最大相对二范数误差。两种布局都通过同一套独算检查。精确相等的故障对照和阈值针对这里的 CPU、输入与实现，不能直接移用到其他精度或非确定性内核。

权重、同机进程和消息内容是真实执行。没有模拟 CUDA Graph 重放、NCCL 网络耗时、远端服务、迁移和多机吞吐。

## 长上下文与历史重分片

第 16–21 章有四组互相校验的实验。所有命令都在 `examples/distributed-inference` 下运行。优先从随包数据读起，再选择要改动的部分。没有多卡也能独立执行前三组。

### 随包结果与手算

```bash
python3 context/read.py
python3 context/boundaries.py --length 27 --stripe 1
```

两条命令只用标准库。`read.py` 核对 `context/results` 下两进程的工作划分、掩码、分段扫描、目标槽、收发量和选词，并复核单卡的地址与误差记录。摘要没有全部张量，重新计算数值差异要用下面的采集命令。`boundaries.py` 分别计算首尾配对、恢复边界和 27 项交接预算。两个参数只改变开头的条带算例，输出的本地页号是逻辑页号。给定容量与预留是假设条件。

若已安装 PyTorch，可再运行 `python context/partial.py`。把相同分数从 0 提高到 1024 和 $2^{24}$，看用已舍入的全局 LSE 反算权重和直接归一化相对指数有什么区别。这个构造不需要 GPU、进程组或模型。

### 预填充、单头长历史与递推边界

沿用[双进程环境](#运行两个-cpu-进程)。Linux，PyTorch 2.14.0+cpu，允许 Gloo 通过本机回环通信。给每次采集选一个新的输出目录。

```bash
python context/routes.py --out runs/routes
python3 context/read.py runs/routes
```

- `packed` 的每一行记录窗口、逐查询可见数和三种路径的最大绝对分量误差。顺序为收齐 KV、发出 Q 并交回局部结果、沿头转置再转回。`useful` 按同一顺序计三条路径的有效配对数，包含查询头。`exchanges` 给出每条路径的调用列表，每次记录三个字节数，依次是发向另一进程的切片、含自发自收的完整发送张量、完整接收张量。后两者相加只表示这一对缓冲同时存在时的大小。两进程各做一次交换就能取得对侧的块。这里未模拟多轮环的通信重叠。
- `swapped` 用 A 的同一行对照交换位置 0、9 前后，全可见与宽度 3 时的两个最大差。
- `windows` 是单独的一层 MQA。用 `--length 32769` 改动这一层的总长度，范围 5–131072。两端各有 4 个查询头，按位置分摊 1 个 KV 头。输入为随机 FP32，按完整 KV 另算 FP64 对照。`stored` 只计分给本秩的有效 KV。完整参照另占内存。窗口 0 专门表示全遮蔽，约定零输出及负无穷 LSE，不与未定义的概率分布比较。
- `segment` 把窗口和递推组合成 3 阶整数矩阵，各进程只从本地三项构造一份，交换段变换后恢复逐项状态。

### 真正迁移一次模型的 KV

```bash
python context/move.py --out runs/move
python3 context/read.py runs/move/result.json
```

先跑固定权重的两层小模型。要运行本课同一份 28 层模型，再按[完整 Qwen3-0.6B](#运行完整的-qwen3-06b)准备依赖和本地目录。每个工作进程只加载自己的权重。两者退出后，单进程才会加载未分片的模型。

```bash
python context/move.py --model "$MODEL" --out runs/move-qwen
python3 context/read.py runs/move-qwen/result.json
```

`move.py` 先让改布局与不改布局两种程序分别自由生成，再用后者的词元固定输入，重跑正确迁移和一次错误注入。输入为内置的 9 项或 27 项提示，随后追加 3 次。`pages.py` 每层每个进程预留四张四槽页，持有奇偶位置的全部头。这个实现只处理单条请求、单行追加，演示有意保留全部源与中间张量。扩展长度时先改页池和独立校验，不能仅替换提示。

`rank0.pt` 和 `rank1.pt` 保留在新目录中。`inspect_move.py` 重组全部位置、头和逐层记录，核对每次完整前缀独算。`result.json` 中 `sent` 为每个源一次搬运的远端 KV 载荷，不计打包、自发自收、协议和后续执行。`writes` 依次记录全局位置、进程、物理页与槽内偏移。各层映射相同，摘要只列一层。`steps` 中 `tp`、`cp` 分别对完整独算求全词表 TV，`same_prefix` 在同一前缀上比较两种正确布局，`fault` 比较正常迁移与故障，`fault_tp` 与 `fault_dense` 分别把故障分支与按头、独算比较。回读检查迁移前的一致性和四组三角不等式。`first` 是这步最新一行首次出现差异的记录名。`kv_rel` 在所有层完整历史上取最大相对二范数误差，`hidden_rel` 比较末行注意力和层输出残差。阈值针对这些固定例子。建议先把每个进程保留的原始记录大小与示例的容量推导分开看。

在迁移后的三次追加中，`steps[j].traffic` 的两条记录按秩排列。前面三项 `new_kv`、`query`、`answer` 是正确迁移且固定输入的一次运行中，各秩向对端发出的新 KV、查询、局部输出与 LSE 的字节数，分别对所有层求和。按交给通信调用的远端张量片计数，不含原有 TP 流量、接收、自发自收或协议。`ordered` 为该秩从页中整理出的全部层连续张量字节数，`heads_cache` 为按头基线在相同长度下的连续历史字节数。两者都与发送量分开。`reserved` 单列按位置分片的页池大小，未测量进程峰值。

### 可选的单卡 vLLM 内核核对

这组另用独立的 GPU 环境。在具备可用 CUDA、Triton 和 **vLLM 0.36.0** 的环境中运行。采集时为 Linux、Python 3.12、PyTorch 2.14.0+cu130、RTX 4060 Laptop GPU。该脚本直接调用这个版本的私有接口，不要覆盖前面的 CPU 环境。没有相应环境时可以直接查 `context/results/device.json`。

```bash
python context/device.py --out runs/local-device
python3 context/read.py runs/local-device/device.json
python context/stress.py --out runs/offset
python3 context/read.py runs/offset/stress.json
```

`placement` 单独在同一张卡上执行每一个逻辑秩的本地长度与槽位函数。`merge` 运行真实打包与解包内核，中间用本地转置代替进程间交换。最后两组故意用错对数底或忽略掩码。`process_peak_delta` 是预热后再跑四组检查期间，PyTorch 跟踪的 GPU 活跃分配峰值相对运行前的增量，包含两片模拟输入、中间换轴和输出，不等于一个工作进程的工作区。没有启动引擎、跨卡 NCCL 或多机服务。

`stress.py` 运行同一版本的打包和归并内核，单独使用两个非空的单键片。`context/results/stress.json` 中 `offsets` 是公共分数，`pairs` 是原始值对。每种精度的 `inputs` 是实际存下的值，`relative` 是用这些输入按等权直接相加取平均的参照。`outputs` 每行对应一个偏移，每列对应一个值对。回读还从返回的 `global_lse` 推算权重和，核对内核输出是否符合本版本的计算顺序。这里要复现偏差，运行核对通过不表示各组都接近参照。人工设置的分数范围不代表模型中出现的范围。

## 专家并行中的动态工作量

在 `examples/distributed-inference` 下运行。Python 3.10 以上仅用标准库可以读完这组随包记录和条件推算。想改路由或改物理表，按下文另跑三进程。

```bash
python3 experts/read.py
python3 experts/balance.py
python3 experts/intervals.py
python3 experts/budget.py
```

[第 22 章的 16 行](../../docs/book/courses/distributed-inference/experts/picks.md)来自 Qwen3.6-35B-A3B 的首层真实选择。`results/routes.json` 在 `experts` 目录下，保存完整输入编号和按选择次序排列的专家 ID。四秩两节点是假设。`read.py` 分别按连续 64 位一组与对 4 取余，计算任务数、按秩去重后行数和按目的机器去重的行数。

### 换位前后的三进程执行

沿用本课 CPU 环境，安装 Python 3.12 与 PyTorch 2.14.0+cpu。在 Linux 本机回环上用 Gloo，无需额外启动器。输出写入尚不存在的新目录。

```bash
python experts/exchange.py --out runs/ep
python3 experts/read.py --run runs/ep
```

[第 23 章](../../docs/book/courses/distributed-inference/experts/dispatch.md)从 `cases.py` 的四个请求开始。`input0.pt` 等文件只给对应进程准备本地权重和输入。`oracle.pt` 是独算所用的完整数据。`rank0.pt` 等文件保留实际接收张量和返回值。`exchange.json` 与随包的 `experts/results/small.json` 使用同一格式。先看 `runs`。

- `base` 为变长交换，`padded` 将每对秩的消息填到两行。`sent` 包括对角线，记录有效行，`splits` 记录实际发送槽数。`received` 逐目的秩列出去程整数头。前六列是版本、批号、实例、尝试、位置、源行。随后每两列为一项选择的逻辑专家和本地槽。来源由接收区段确定，系数另传。`work` 的每项保存物理槽、接收行与选择下标。`back` 逐来源秩给出实际取回的回程头。
- `flip` 只交换 B 的两个专家，系数次序不动。`wrong` 故意按去程位置使用反序的结果。`next_out` 和 `next_wrong` 用两种输出分别做下一次路由和计算，系数仍沿用每行的两列常数。`relative` 对照各分支自己输入上的独算。不要用第二次独算通过来判断第一次回送正确。
- [第 25 章](../../docs/book/courses/distributed-inference/experts/epoch.md)在 `worker` 中先分发第 5 批，再在秩 1、2 间对传专家 2 和 4。`new` 为先完成的第 6 批，`late` 是保留旧表后再完成的第 5 批。`slot_error` 与 `scale_error` 是两个错误对照下，**回送前**的局部结果相对正确值的最大绝对差。

回读脚本针对书中预设输入，重建段长、完整整数头、展开次序和带身份的回程，不会从几个误差标量恢复全部向量。可先在 `complete` 改同一段的排列，再独立更新预期次序，保留逐项的身份检查和主进程的数值参照。实验固定三个进程、同一层、一次只有一个合法的全组调用次序，未实现在线服务或失效恢复。

### 可选的 Qwen3.6 实跑

[首层实验](../../docs/book/courses/distributed-inference/experts/replay-ep.md)沿用[语言模型实验包](https://jnfkdsn.github.io/blog/examples/labs/language-models.zip)中的 `examples/language-models/experts`。只用其中的 `q.json`、`weights.py`、`mixers.py` 和 `hybrid.py`。在本仓内可直接设 `LM=../language-models/experts`，分开下载时把 LM 改成另一个包解压后的相应目录。该目录提供固定版本的读取与首层前缀实现。没有权重也可以运行本节最上面的四条命令。

```bash
LM=../language-models/experts
python "$LM/weights.py" q runs/q36
python experts/exchange.py --out runs/ep-q --qwen "$LM" runs/q36
python3 experts/read.py --run runs/ep-q
```

第一条 Python 命令从 [Qwen 模型仓库](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7)按范围取回 40 份切片，需要 curl 和支持分段下载的网络，已有缓存会校验后复用。本机已有全部官方分片时也可追加 `--local 分片目录`。接下来两条不访问网络。此次只重放两个末行的八位路由专家。`experts/results/qwen.json` 中 `crossed` 交换专家 11 的两项系数，`after_side` 则在正确路径加回共享分支和残差后与独算比较。不同 CPU 的微小舍入差异不要求逐位一致。

### 上游算法与 H800 轨迹

[装箱与分派](../../docs/book/courses/distributed-inference/experts/minimax.md)的 `balance.py` 默认穷举小规模问题，另给出复制后的整数流和延迟切换。若已有可信的 [EPLB 固定版本](https://github.com/deepseek-ai/EPLB/tree/d52c72d5b2f2fb4c41afbf8eb21366820239913d)，在 CPU 环境给 `python experts/balance.py --eplb` 追加包含 `eplb.py` 的目录。它会核对文件版本，逐一对照 210 组装箱，并打印四逻辑组的分层映射。

[区间分析](../../docs/book/courses/distributed-inference/experts/timeline.md)默认只回读算出的统计量与首个片段。如要重做全量统计，在 [DeepSeek 原始记录](https://github.com/deepseek-ai/profile-data/tree/449602428a1b023acb8a505d4f34fef536535db6)下载 `prefill.json` 和 `decode.json`，放在同一个目录，如 `runs/h800`。`intervals.py` 会先核对散列，再取秩 0 的 GPU 区间并集。两次运行都使用模拟均衡路由。

```bash
python3 experts/intervals.py --raw runs/h800
```

[第 26 章](../../docs/book/courses/distributed-inference/experts/shared-link.md)与[第 27 章](../../docs/book/courses/distributed-inference/experts/compare-afd.md)的 `budget.py` 只用假设时长。`pipeline` 返回每批三段起止时间。`handoff` 的元组为专家到达、历史就绪、词元交付与是否同时满足时限。`sweep` 先给等间隔启动的最优值，再按总时长、注意力卡数、微批数打印放宽限制后的候选。注意力卡数为 0 表示合并部署。在 `q=2.25` 一组，检查是否仅改变启动次序就能改变部署选择。可改成自己的设备服务曲线，先检查工作区和权重是否放得下。

## 跨阶段交接

从 [第 28 章](https://jnfkdsn.github.io/blog/book/courses/distributed-inference/transfer/interference.html)开始。位置均从 0 计数。在 `examples/distributed-inference` 下用 Python 3.10 或更新版本，以下程序仅用标准库。

```bash
python3 transfer/read.py
python3 transfer/mix.py --wire 5 --trace
python3 transfer/tiles.py
python3 transfer/tiers.py
python3 transfer/tiers.py --slots 2 --cost-f 2
python3 transfer/adapt.py --rates 1 4 1
python3 transfer/safety.py --order BAC
python3 transfer/stream.py
python3 transfer/credits.py --pages 4
python3 transfer/ledger.py
```

- `read.py` 回读 [P 到 D](./transfer/results/handoff.json)和[特征装配](./transfer/results/media.json)的实际观测。前一份先核对与第 21 章相同的输入，检查每组读取、复制、开始使用与归还的顺序。后一份由数值输入重建红蓝两幅图的内容指纹，从词元编号定位占位区间，再重建两套网格中的每个坐标。完整词表距离来自采集时的张量，随包摘要不足以重新计算。
- `mix.py` 给两种部署同样的到达和输出任务。`mixed` 让旧请求分处两卡，`mixed-pair` 预先放在同卡，`split` 分离执行。加 `--trace` 后按设备分别列出卡号、起止毫秒、提示行数与解码请求名。程序末尾另列两份提示到达的分离时间线，固定交接 5 ms。试着把 `--wire` 改成 0 或 1。`tiles.py` 先复查目标地址，再算一槽、两槽与四槽的最早时刻。`stream.py` 检查分段音频的两个边界值、切点 7 和 8 对下采样中心的影响及音画可交付进度。
- `tiers.py` 先比较主机、远端和重算路径，再用树形动态规划分配缓存页。`a` 和 `e` 两行分别是各自子树的最优节省时间，`by slots given to a` 依次给 a 子树零页到全部页，`recovered` 是回溯出的保留集合。另用穷举逐个前缀回放。改变 `--cost-f`（每次命中 f 省几毫秒）或 `--ef`（走 ef 的请求数），观察最优集合何时改变。
- `adapt.py` 默认三次实际带宽为 1、4、4 MiB/ms。改动最后一个数，比较做选择时的预测和最后的余量。用 `--deadline 5` 观察所有档位都赶不上预测期限时在哪一步停止。档位、带宽和时限是推演条件。
- `safety.py` 在同一初始状态下分别试给 C 零份资源、单独一页、单独一个暂存槽和两者一起。每对数依次表示页与槽。`--order` 只决定优先检查谁，每一步仍须满足该请求的剩余需求。比较 `ABC` 与 `BAC` 的完成顺序和最终判断。
- `credits.py` 比较严格排队和允许小请求绕行，调到六页再看重试。`ledger.py` 读取第 21、26 章所用的原始摘要，计算共同空间预算，再复算一条独立双图请求的前两次交付。这些时间、资源和失败序列均为模型推演。

<a id="可选的完整采集"></a>

### 可选采集　双进程 KV 读取与单卡视觉特征交接

以下两项采集共用 Python 3.12 和 CUDA 13 版 PyTorch。实测 Linux x86-64、Python 3.12.4。单独准备环境，不改前几个专题的 CPU 环境。两项互不依赖，图像实验不用安装 NIXL。请保留断言，不加 `-O`，输出目录每次用新名称。

```bash
python3.12 -m venv "$HOME/.venvs/transfer"
source "$HOME/.venvs/transfer/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0
python -m pip install numpy==2.4.6 transformers==5.27.1 huggingface-hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0 pillow==13.0.0
```

**双进程读取 KV。** 用本页开头的 Qwen3-0.6B 固定快照。每个进程在 CPU 上加载一份 FP32 模型，需有足够的主机内存，本次主机有 16 GiB。安装 NIXL 1.5.2 对应的 cu13 包。随包的 [安装清单](./transfer/nixl.txt)取自[固定版本 vLLM 的 KV 连接器依赖](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/requirements/test/kv_connectors_cuda.txt#L1920-L1933)，这里只补装两个轮子。要求能加载 CUDA 13 运行库与 UCX，允许本地回环。若使用 WSL，请确保驱动库目录可见。数据经过主机内存，未使用 GPU 间传输。

```bash
export MODEL="$HOME/models/qwen3-0.6b"
python -m pip install --only-binary=:all: --no-deps --require-hashes -r transfer/nixl.txt
python transfer/handoff.py --model "$MODEL" --out runs/pd
python transfer/read.py --kv runs/pd/handoff.json
```

`bulk` 按层读取完整提示，`window` 用两个七层槽，`prefix` 从实际压紧的十六行缓存继续。`expired` 模拟版本过期，`int8` 在两端转换格式。`swap` 只在隔离的错误对照中继续使用已经查出错层的历史。这个程序只允许本机父子进程间交换元数据，不能作为远程服务使用。每次提交可能立即完成。比较第 1 到第 4 次预测时用相同前缀，即使负对照偏离也不改变下一个输入。完整重算文件 `reference.pt` 有四行，其他同名张量按末尾对齐。模型首次生成 576 的两条重算路径留四行，直接消费 576 的路径留三行。

**图像特征。** 使用 [Qwen3.5-0.8B 的固定快照](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。本次在一张 RTX 4060 Laptop GPU 上用 BF16 和 eager 注意力，卷积与递推使用 Transformers 内置的 PyTorch 路径。无需外部媒体数据。脚本生成两组固定 RGB 数值，实际编码后经主机字节重组。没有分别部署 E、P、D。

```bash
export VISION="$HOME/models/qwen3.5-0.8b"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir "$VISION" --include "*.json" --include "*.safetensors"
python transfer/media.py --model "$VISION" --out runs/rgb
python transfer/read.py --media runs/rgb/media.json
```

已有快照可略去下载。单个分片的 SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。`rows1.pt` 至 `rows3.pt` 各含四行，依次为原生、按片段装配、颠倒两幅、只换网格。`next1.pt` 至 `next3.pt` 各含三行，依次为含首项的完整重算、正确位置增量和错误位置增量。`next` 中编号 248046 是消息结束标记，分词器默认略去特殊标记，解码文字为空。不同设备、后端和精度可能改变差值。要检查交接，先核对特征和坐标，再在同一环境内比较分布。
