# vLLM 推理引擎与编译实现

第 1–4 章跟踪一次生成如何经过引擎，第 5–9 章追踪每批输入与 KV 页的分配、共享和回收，第 10–15 章进入 Model Runner V2，复查 Qwen3 的模型前向、采样和批次差异。以下命令在 `examples/vllm` 下运行。可以先读留存记录，再决定是否需要安装 vLLM。

## 第 1–4 章，在 CPU 上检查请求与交付

Python 3.10 或更高，仅需标准库。保留解释器的断言检查。

```bash
python3 read.py
python3 read.py 2 --delta-mib 18
python3 read.py 3
python3 read.py context
python3 read.py 4
python3 read.py rows
```

- 第一条默认读第 1 章。对照 [高层输出](results/entry/first.txt)，逐次检查模型输入是否真能从已知编号取出，核对核心新增与前端累计。
- 第 2 章读取首层权重比较结果、页池和映射记录，重算容量。`--delta-mib` 只调整预热后的预算，固定物理粒度与保留上限。比较 `17` 和 `18`。
- 第 3 章先沿 `pair` 的两个子请求恢复两份续写，然后在四次独立运行中核对前端与核心的请求归属。`rows` 单独显示同进程混批时的位置、槽、页和取行。`context` 比较两次聊天请求的完整输入与真正提交的生成上限。
- 第 4 章查看异步输出、跨词元停止、HTTP 断连和重试。进程内事件按各自记录的顺序排列。对照 `stream/front.txt` 与 `stream/core.txt` 时先找 `uid`。`python3 read.py 4 --root runs` 只需 `runs/stream` 下的一对文件。程序要求看到旧请求离开核心活动集合、相关决定完成确认（包括空结果）、重试的确认与前端接收一致，以及新流的响应编号与结束标志。`reopen` 和重试具有相同输入。生成编号相同时，程序还会比较拼接后的增量文字和 HTTP 客户收到的文本。另报空闲块增量和槽位复用时机。若显示“未观察到槽位提前复用”，这次采集没有覆盖该种交错。

`python3 read.py all` 依次执行这些分析。程序不会启动模型或发出网络请求。可以复制 [results/entry](results/entry) 改动副本，使用 `--root 副本路径` 读取。根目录下应直接是 `single` 等运行目录。

### 原始记录的含义

每个 `.txt` 事件文件按行存储 JSON，`first.txt` 是单独的程序输出。`i` 在各文件内从 0 编号。前端文件与核心文件即使 `pid` 相同也独立编号。`seq` 由观察程序按调度顺序赋给决定，用来找回同一份决定的执行与确认。它不等于前端第几次调用，也没有时长单位。

| 目录 | 内容 |
|---|---|
| `single` | 同进程、同步调度。`front.txt` 兼收核心、装载和实际输入事件。先跟踪 A，再请求两条续写 |
| `budget` | 只检查自动容量路径。`front.txt` 包含预热前后的两次映射计算 |
| `local-sync`、`mp-sync`、`local-auto`、`mp-auto` | 分别记录前端和核心。先交 A、B，B 结束后再交 C，全部完成后交 D。`auto` 保留调度默认选择 |
| `rows` | 单独的同步运行。复制设备张量到 CPU 便于检查，不用来测量性能 |
| `stream` | 生成器、慢消费者、停止串、回环 HTTP、聊天模板。两份记录通过完整内部号对照 |
| `context` | 只改变上下文上限，重发 `stream` 中的聊天请求。`read.py context` 需要同时有这两组记录 |
| `practice` | 独立实践的一组新请求。自行阅读 [前端](results/entry/practice/front.txt)、[核心](results/entry/practice/core.txt)和[配置](entry/practice.json)。分析程序不处理这一组 |

`send` 是进入提交调用，`accepted` 表示已在核心登记。`scheduled`、`submit`、`runner_return`、`confirmed` 分别标记作出调度决定、调用执行、运行器返回和调度器处理输出。`slots` 表示主机当前记录的请求槽，`free` 为空闲块数。不要用包装函数返回代替 GPU 完成。`received` 在前端输出处理前，`yield` 在消费者读到一份结果后。`asgi_write` 记录应用发送调用返回，`sse` 在客户端解析事件后。没有设备时间线。

## 第 5–9 章，在 CPU 上重建每轮调度

[第二组记录](results/schedule)也只需 Python 3.10 及以上的标准库，不要用 `-O` 跳过断言。第一次可以只跟一条请求。运行第一行，找到 B 的三段提示。再运行第二行，检查位置 46 处于哪一页、送入了哪个槽。

```bash
python3 schedule/read.py 5
python3 schedule/read.py 6 --case chunk
python3 schedule/read.py 6 --case share
python3 schedule/read.py 7
python3 schedule/read.py 6 --case together
python3 schedule/read.py 8
python3 schedule/read.py 9 --case pressure --detail
python3 schedule/read.py 9
```

[阅读程序](schedule/read.py)接受 `--case 文件名去掉后缀` 和 `--root 记录目录`。第 9 章可加 `--detail` 展开每次失败的容量检查、驱逐、决定后的队列、Q 的设备输入区间和交付内容。`python3 schedule/read.py all` 读取这一专题的全部正文样本。阶段实践单独提供[输入](schedule/exercise.json)和[留存记录](results/schedule/investigate.txt)，阅读程序不分析实践题。

| 文件名 | 保持或改变的条件 |
|---|---|
| `chunk`、`wide` | 同三条请求，行数预算 32 或 64。B 分段计算，C 在第一轮后才提交 |
| `share` | 共享时原页仍在用、已经释放、提示恰好填满页、改首项或隔离标记 |
| `together` | 让 `share` 的 X 和 Y 同一轮进入，检查 Y 在前的张量布局和 X 写入的共享页 |
| `scores` | 先预热，再对比从头计分、默认读取策略和显式启用前缀读取的两个相邻起点 |
| `fifo`、`window` | 同一组计分请求能否被排序探测选中。准入窗口分别为 0 和 2 |
| `arrival`、`protect` | 旧前缀可能被新请求覆盖，改变接纳顺序，比较两条请求合计工作量 |
| `pressure`、`cold`、`extra`、`margin` | 两条长请求同时增长。基准、关闭前缀缓存、增加页数、留出水位 |
| `late`、`equal`、`sweep1`、`sweep4`、`sweep7` | 第三轮后加入 R，先区分队列规则与优先级，再改变 R 的长度 |
| `strict`、`loose` | 加长 Q，关闭前缀缓存。比较检查完整输入与只检查当前块 |

### 怎样从文件复原执行过程

每行一条 JSON，`t` 从第 1 轮调度开始计数。`add` 写在两次调度之间，`t` 表示已完成的轮数，开头为 0。一次运行内用 `add` 的 `uid` 和 `name` 对齐内部请求与前端输出。位置、设备行号和槽号都从 0 开始。

- 从 `before` 看进度与队列。`probe` 是排序估计，`lookup` 才是准备接纳时的查找。`allocate` 同时保存分配前后的页池，`given` 为 `null` 表示失败，`[]` 表示成功但无须新增页。`evict` 发生在分配内部，比这次分配的返回记录更早。
- `decision` 同时保留消息和发出后的请求状态。将 `new` 的整表与以后各轮 `delta` 的新增页拼起来，按 `inputs.uids` 与 `offsets` 找回设备上的位置、输入编号、块表、写入槽与取行索引。
- `sample_logits` 记录采样路径的词表投影，`prompt_logits` 记录提示计分路径的投影，并另算目标词的对数概率。`settled` 在调度器处理模型返回之后，`deliver` 在前端输出处理之后。`end` 是请求全部结束时的池状态。

[核对程序](schedule/check.py)从消息和已知编号重建每轮输入，用完整的词元前缀和隔离标记检查每个命中页的身份，按引用恢复空闲页集合，重算排序探测、准入条件、分配前后引用与写入槽，比较对外命中统计与首次成功准入，把采集时独立计算的分数与前端逐项对照。假如一次检查失败，先保留原记录，找到最早的分歧。这些判断只适用于本组的同步、单缓存组、普通文本生成和单请求提示计分。检查不要求不同批形的结果逐位相等。

## 第 10–15 章，从请求状态追到生成结果

[第三组记录](results/runner)可直接用 Python 3.10 及以上标准库阅读。命令在本目录运行，保留断言。

```bash
python3 runner/read.py 10
python3 runner/read.py 11
python3 runner/read.py 12
python3 runner/read.py 13
python3 runner/read.py 14
python3 runner/read.py 15
```

- 10　先看 [pressure](results/runner/pressure.txt) 的 Q 在第 2、5、6 轮的位置。再查 [chunk](results/runner/chunk.txt) 的 B。打印的两对区间都不含右端点。第一个区间沿请求自身定位，第二个区间沿本批排列定位。最后三列是第一行 KV 槽、候选编号与有效数。
- 11　查看[排序实验](results/runner/classify.txt)和实际取行。每种分段分别给出请求数和行数。记录来自 [classify.py](runner/classify.py) 调用固定版源码，装载模拟状态，不执行投机前向。执行 `read.py` 不需要 vLLM。
- 12　[layer](results/runner/layer.txt) 保留首层参数分段、两次前向的局部对照、首层头 0 的注意力权重和最终词表得分。`checkpoint_files` 是完整模型的文件总数，`reference_files` 是首层独立复算打开的文件。每个节点的 `pair` 是实际值和参照值各自末行的前三个分量。`relative` 用全部所比较的行。`reread` 从实际 KV 重算末行，`vocab` 用模型末尾真实隐藏行做独立投影。其余首层参照从磁盘张量对完整序列重算。标准库命令只能复核记录，重新计算完整张量需运行 [layer.py](runner/layer.py) 所在的采集流程。
- 13　[together](results/runner/together.txt) 与 [flashinfer](results/runner/flashinfer.txt) 先查预热后的空闲槽，再看同一批共享页如何被首层使用。`write` 为首层 K、V 写入后的逐项检查。`forward` 是首层实际元数据，FlashInfer 的 `view` 按工作区是否共用同一存储和布局编号，限本进程内比较。`devices` 为单步设备活动计数，`kernels` 只留名字匹配的部分。程序由长度、块表推导页索引偏移和末页长度。
- 14　对照 [raw](results/runner/raw.txt) 与 [processed](results/runner/processed.txt)。`choice` 保留八个高分项和必要时额外的被选项，列出过滤前后分数。被排除的分数记为 `null`。`logp` 是对两份完整张量各自独立计算的被选项对数概率。`reply.targets` 直接取前端返回的累计编号和相应对数概率。命令验证有效行与实际分数，支持集足够小时另从留存列重新归一化。
- 15　[neighbors](results/runner/neighbors.txt) 以单独 B 为参照，`comparison.stages` 中四项为最大绝对差、末行最大绝对差、有差异的行数、首个不同的局部行号（相同时为空）。`history` 沿各自块表读回 28 层缓存，按层给出最大差和不同的位置数。先从本次行表找出 B 的预测行，再从块表计算它在每一层需要取回的历史位置。`pair` 按两组名字和步次直接比较，共九对，每对两步。`stages` 在这里仅给每处最大绝对差，`kv` 逐层保存最大差，`columns` 统计不同的词表列，`tv` 是用 FP32 softmax 估算的总变差。`vocabulary` 另存 `solo` 和 `n15` 首步的不同列、其余列的指数和、两种精度下的概率变化与独立投影结果。标准库按共同分母合并相同分数的列，复算这对极小的距离。`common` 两步都限制只能发 12095，应查看限制之前的分数。[scores](results/runner/scores.txt) 单独重做第 8 章。两组均有 `isolated`，例如 `33@16` 为总行数 33、真实输入从第 16 行开始，值是全部真实行和末行的最大绝对差。`swap` 只在副本中替换末层的预测行。

默认读随书记录，程序会打印实际路径。加 `--case` 只需要一份同名的 `.txt` 记录，`--root` 指向保存记录的目录，文件不足时会提示缺失，不从随书目录补齐。例如只有 `together.txt` 时用 `python3 runner/read.py 13 --case together --root runs/runner`。这能复查一个后端，比较两个后端仍需两份结果。

| 章 | `--case` 可选组名 |
|---|---|
| 10 | `pressure`、`chunk` |
| 11 | `classify`、`chunk` |
| 12 | `layer` |
| 13 | `together`、`flashinfer` |
| 14 | `raw`、`processed` |
| 15 | `neighbors`、`scores` |

不加 `--case` 会复查该章所有组，`python3 runner/read.py all` 顺次复查六章。[核对程序](runner/read.py)按同步无草稿路径重建有效输入与累计输出。每组会先读预热后的空闲槽数组 `available.free`，再按实际登记和删除顺序重建槽号。除上述特殊事件外，[观察器](runner/tracing.py)沿用第 5–9 章的事件含义，`release` 记录处理删除前后两个映射，`gather.idx` 按批内顺序给出持久槽。文件中的内部请求号只在本次运行中使用。设备读取用于核对数据，记录不含性能结论。

[独立实践三](runner/exercise.json)与[未解读记录](results/runner/exercise.txt)单列。可以按 `t` 和 `event` 分段查看，分析程序不处理这份实践。

## 在本机重新采集（可选）

真实记录来自单张 RTX 4060 Laptop GPU，WSL2，Python 3.12，BF16，V1、Model Runner V2，eager。上游使用 [vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94)。模型是 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)。包内不带权重、CUDA 和第三方库。建议新建环境，避免改变其他课程的 PyTorch 版本。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install vllm==0.36.0 torch==2.14.0 triton==3.8.0 \
    transformers==5.27.1 tokenizers==0.23.3 flashinfer-python==0.7.6.post1 \
    httpx==0.29.0 fastapi==0.136.3 starlette==1.11.2 uvicorn==0.58.0
python -c "import torch,vllm; print(torch.__version__,torch.version.cuda,vllm.__version__,torch.cuda.is_available())"
nvcc --version
```

这组记录的 PyTorch 为 `2.14.0+cu130`，使用 CUDA 13.0 的编译工具。先确认本机驱动、平台和 wheel 匹配。FlashInfer 可能即时编译。若系统优先选中了旧版 `nvcc`，检查 `CUDA_HOME`、`PATH` 与链接库路径。实测用 `nvidia-cuda-nvcc==13.0.88`，WSL 的驱动库在 `/usr/lib/wsl/lib`。已有匹配工具链时不用重复安装。若仅在虚拟环境安装 CUDA 13 拆分包，可在激活后这样指定位置，保留已有搜索路径。

```bash
python -m pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-cuda-cccl==13.0.85
export CUDA_HOME="$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$VIRTUAL_ENV/cuda-link"
ln -sfn "$CUDA_HOME/lib/libcudart.so.13" "$VIRTUAL_ENV/cuda-link/libcudart.so"
export LIBRARY_PATH="$VIRTUAL_ENV/cuda-link:$CUDA_HOME/lib:/usr/lib/wsl/lib:$LIBRARY_PATH"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/cuda-link:$CUDA_HOME/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
nvcc --version
```

已有同一版模型时，直接将 `MODEL` 指向本地目录。需要下载时运行以下命令。

```bash
MODEL="$HOME/models/Qwen3-1.7B"
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
    --local-dir "$MODEL" --include config.json generation_config.json 'model*.safetensors' \
    model.safetensors.index.json tokenizer.json tokenizer_config.json
```

### 第 1–4 章的采集

先运行 [普通离线调用](entry/first.py)。再选需要的模式，逐个启动独立进程。每次运行新建 `runs/模式名`，已有目录会保留并报错。另选 `--out runs2` 即可重做。

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
VLLM_ENABLE_V1_MULTIPROCESSING=0 python entry/first.py "$MODEL"
python entry/capture.py single "$MODEL"
python read.py 1 --root runs
for tag in budget local-sync mp-sync local-auto mp-auto rows stream context
do
    python entry/capture.py "$tag" "$MODEL" || break
done
python read.py all --root runs
```

[采集入口](entry/capture.py)检查发行版和输入。在运行进程内，[观察代码](entry/probe.py)临时包装这个版本的若干内部方法。多进程模式使用 spawn，子进程重新导入入口时也安装核心观察点。它们不写入上游安装目录。`budget` 假定这份模型的层数和缓存布局，并依赖可扩展缓存路径。若平台没有进入此分支，先核对运行日志与生效配置，不能用其他设备的页面数替代本地测量。

[异步实验](entry/streaming.py)还会在 `127.0.0.1` 的临时端口启动一次本机 HTTP 服务，完成后关闭。使用 vLLM 自带的应用和路由，由脚本控制客户读到首项后退出。若客户关闭之前服务已算完，或发送与监听走了另一条分支，就可能看不到预期的撤销。先查 `stream/front.txt`，不应人为补事件。需要复查网络中断时可以在脚本中调整第一次请求的生成长度，注意提示加输出不能超过 192。

离线采集支持 `--prompts 新文件.json`，格式见 [prompts.json](entry/prompts.json)。独立实践用 `python entry/capture.py practice "$MODEL"` 单独采集，可修改 `entry/practice.json` 的提示和停止条件。`close_after` 计数客户端读到的非空文本片段。只用合成输入，记录里会保存完整词元和输出文字。换输入后，首先检查这份记录本身能否解释输入、输出与状态变化。不要要求随机后缀、响应分片、设备容量或批次次序与留存记录相同。

### 第 5–9 章的采集

沿用上面的环境和本地模型。每个样本各自启动引擎。可以先采一份 `pressure`，不必重跑前一专题。默认在 `runs/schedule` 写入同名文件，拒绝覆盖。要换目录，采集时用 `--out`，读回时用 `--root`。

```bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python schedule/capture.py pressure "$MODEL"
python schedule/read.py 9 --case pressure --detail --root runs/schedule
```

其余正文样本可分别选取。每项都要重新装载权重。下列两组跑完后，连同已有的 `pressure` 就可整组读回。

```bash
for tag in chunk wide share together scores fifo window arrival protect cold extra margin late equal strict loose
do
    python schedule/capture.py "$tag" "$MODEL" || break
done
for n in 1 4 7
do
    python schedule/capture.py sweep "$MODEL" --pages "$n" || break
done
python schedule/read.py all --root runs/schedule
```

[采集入口](schedule/capture.py)生成指定词元，直接使用本地同步引擎，固定贪心、忽略 EOS。实际池大小见 `init`。若改变预算，要保证单条请求的最大上下文能装入池内。[观察代码](schedule/observe.py)只在这个进程里插入观察点，会拷回设备数据并做额外的词表运算，不能用日志间隔比较性能。记录包含完整输入与输出，只用合成数据。

实践另运行 `python schedule/capture.py investigate "$MODEL"`。改变条件时先复制 [exercise.json](schedule/exercise.json)，例如用 `--exercise my.json --out runs/variant` 采集第二份。按到达次序排列，名字唯一，输入和输出总长不超过 192，最后一条到达前保持引擎还有工作。若某一轮不再推进，程序至多运行 64 轮后会报错，保留未完成的记录供定位。

### 第 10–15 章的采集

使用上面的同一套环境和模型。完整保留 `entry` 与 `schedule`，本专题复用其中的请求和驱动。先试一组，再按研究问题选择。每条 GPU 命令新建一个引擎，串行执行。程序拒绝覆盖已有文件。中断后改用新的 `--out` 目录。

```bash
python runner/capture.py pressure "$MODEL"
python runner/read.py 10 --case pressure --root runs/runner
```

上面两条命令就可以核对自己刚采集的 Q。对照随书实验时用 `python runner/read.py 10 --case pressure`。如果要复查本专题全部实验，继续采集其余记录。

```bash
for tag in chunk layer together flashinfer raw processed neighbors scores
do
    python runner/capture.py "$tag" "$MODEL" || break
done
python runner/classify.py > runs/runner/classify.log
grep '^{' runs/runner/classify.log > runs/runner/classify.txt
python runner/read.py all --root runs/runner
```

[classify.py](runner/classify.py) 需安装对应 vLLM、Torch、NumPy 和 FlashInfer。用 CPU 张量调用分类逻辑，没有实际启动推理服务。GPU 实验还需按上文准备工具链。两种注意力后端的 [backend.py](runner/backend.py) 使用 Torch Profiler，设备活动依赖可用的 CUPTI。无法采集时以实际结果为准，缺失活动不能推断没有执行。不同设备若自动选中其他后端，先检查实际类型与元数据字段。采集针对本版这两套实现，不保证可直接套用到其他模型或后端。

[compare.py](runner/compare.py)会另算线性层和词表投影，并保存部分中间张量。与 [layer.py](runner/layer.py) 一样需要额外主机和设备内存。换 GPU、精度、工具链或后端，首个差异位置、具体数值与首选编号均可能变化。只在自己的合成输入上运行，记录会包含完整编号。

单独采集实践用 `python runner/capture.py exercise "$MODEL"`。
