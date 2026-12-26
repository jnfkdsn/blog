# 大模型推理原理 · 请求执行、推理性能、分页共享与迭代调度

[课程首页](https://jnfkdsn.github.io/blog/book/courses/inference-systems/) · [环境矩阵](../environments/README.md) · [独立取行包](https://jnfkdsn.github.io/blog/book/labs/#inference-rows)

保留解压后的目录结构。以下命令均从 `examples/inference-systems` 运行。原始输入在 `cases/`，课程插图和对照使用的记录在 `results/`。希望保存自己的输出可以先建 `runs/`。下文的 Python 指当前实验所用的解释器。

## 只用 Python 3.10 或更新版本

```sh
python3 run.py request
python3 run.py request --stop 198
python3 run.py request --chunk 2
python3 run.py rows
python3 run.py rows --reverse --b short
python3 run.py check
python3 comparisons/read.py
```

第一、二章回读[真实权重结果](./results/qwen.json)，按所选停止和分组规则再走一遍。默认第四轮选出 13，此时已知 8 个 token，KV Cache 只覆盖前 7 个位置。第二条在第二轮选择换行时停止，第三条让已选和已交付暂时不同。`request` 只重放这条确定的序列，不能用它给新提示做预测。

第三章把[一轮输入](./cases/three.json)交给 [plan_rows](./engine/rows.py)。试试把 B 的要求在 `both`、`next`、`score`、`short` 之间切换。后两者只计分，前者保留 B 的整段计算，后者不计算末项。`--reverse` 单独改变顺序。`rows` 只构造行表、可见掩码和需投影的来源行，尚未执行模型。

第四章的 `check` 读取三份[事件记录](./results/cancel.json)，从原始请求、规定的轮次和已提交的结果重建输入与交付。运行 `python3 -m unittest checks.test_events` 可以单独检查错误记录，无需模型或 PyTorch。

[检查器](./checks/events.py)只针对这里的同步执行规则。它核对请求到达、轮次、输入位置和编号、计分与续写的来源行、每次提交和发送的时间、片段的顺序、取消与最后一次使用。正的对数概率显然不合法，但只凭事件无法判定一个有限的负值是否来自正确的模型。数值和 KV 由下面的独立前向验证。新设计若允许异步提交或改变发送策略，需要同时说明哪些依赖仍成立。

[`comparisons/read.py`](./comparisons/read.py) 则按[离线 GPU 记录](./results/vllm.json)逐轮核对这八个请求的输入、词表投影、累计编号和分数。留意 `score` 的 `heads [1, 3]`。在这次同步运行中，达到长度上限的请求在最后一轮返回结果前释放缓存。主动取消的请求在取消调用和返回之间释放缓存。用 `python3 -m unittest checks.test_vllm` 可以检验交换两条事件的顺序、删去输出或损坏提示分数会有什么后果。无需安装 vLLM。

## 用两层模型执行第 3–4 章

选用 [torch-cpu](../environments/README.md) 环境。程序从同包 `shared/models` 加载定义，固定种子 17，单线程双精度。无需外部权重。

```sh
python3 run.py mixed
python3 run.py mixed --reverse
python3 run.py mixed --b short
python3 run.py stream --mode single
python3 run.py stream --mode merge
python3 run.py stream --mode cancel
python3 -m unittest discover -s checks
```

- 沿 [mini.py](./engine/mini.py) 看同一层怎样投影所有新行、再按身份拼接历史。`verify` 将每条请求从头独立算一遍，逐行、逐层比较，绝对容差 $10^{-12}$。正常路径还应得到 B 的对数概率约 −3.71923。故障路径只让最后一层 B0 多读一列，得到 −3.66727。八种条件保存在 [mixed.json](./results/mixed.json)。
- 沿 [service.py](./engine/service.py) 从请求表进入同一份取行和前向。`cases/streams.json` 给定轮次、到达和交付延迟，时钟是假设值。`turns` 记输入和来源行，`events` 记事件。`commit` 的后三项是输出序号、编号和本轮已算长度。`send`、`receive` 后面是起始序号和这一段的编号。`cancel` 后列出被撤下的待发编号，`discard` 指出丢弃的本轮行号，`release` 表示同步程序交还缓存使用权。B 的提示分数作为旁路标量记录，不计入编号流。
- [事件读取器](./checks/events.py)单独检查提交、发送、接收和退出。对照 A 的收到时刻，逐项为 6、10、13、15，合并为 6、13、15，取消后只有 6。C 在取消分支第四轮移到行 0。

## 让自己的取行程序驱动模型

先用独立包检查自己的程序，再将同样的命令放在 `--planner` 后面，后面所有参数都属于自己的程序。每轮用标准输入发送一份 JSON，读一份 JSON，不向它提供旧 KV 或参考答案。只运行你信任的程序。例如将实际路径填入 `MY_PLAN`。

```sh
python3 run.py mixed --reverse --planner python3 "$MY_PLAN"
python3 run.py stream --mode cancel --planner python3 "$MY_PLAN"
```

[入口检查](./checks/contract.py)核对来源位置和请求归属。你可以改写取行算法，不必改模型。正常实验送出的段全部有合法来源，缺行情况在独立包单测。

## 重新生成 Qwen 记录

这是另一套 [hf-qwen](../environments/README.md) CPU 环境。Python 3.12、torch 2.7.1+cpu、Transformers 4.49.0。检查点为 [Qwen2.5-0.5B 基座](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，约 1 GB，执行需另留数 GB 内存。使用空目录或已有同版模型。第一次下载需要网络，已有文件去掉 `--download`。

```sh
export MODEL="$HOME/models/qwen25-base-course"
python3 ../language-models/checkpoint/common.py "$MODEL" --download
mkdir -p runs
python3 qwen.py "$MODEL" > runs/qwen.json
```

[主程序](./qwen.py)先核验七个文件，再分别运行逐请求完整前向和[混批执行器](./engine/qwen.py)。可在模型路径后追加 `--planner python3 "$MY_PLAN"`。`calls` 与 `early` 对照不同上限，`reference_scores` 给提示及参考续文计分，`replay` 检验重算末位。`batches` 中 AB 和 BA 都先为「北京」计分，第二次才读入「北京。」。错位对照只改第一次 B 的旋转位置。`tv` 是第二次末行分布与整段参照的总变差距离。正常计算逐层核对 KV 和各行 logits，绝对容差 0.001，相对容差 0.00001。这里只使用短序列的完整注意力，配置关闭滑窗。4.49.0 的 eager 路径可能打印滑窗提示。

## 第 1–4 章的两项 GPU 对照

**投影显存。** 用 [torch-gpu](../environments/README.md) 和支持 BF16 的 NVIDIA GPU。运行 `python3 projection.py --lengths 128` 先看最小的一组。默认运行 `python3 projection.py`，比较长度 128、512、1024。它只使用随机矩阵，显存紧张时单独运行短输入。[每行一个 JSON 的测量结果](./results/projection.txt)分别给出当前分配和新增峰值的字节数。不要用这些数推断完整模型吞吐。

**vLLM 同步请求。** 单独新建 Linux x86-64 Python 3.12 虚拟环境。标定组合在本次 WSL2 的 RTX 4060 Laptop GPU 上执行过。精确的旧版内部观测接口与版本绑定，其他机器可直接读取记录。独立安装示例如下，下载体积较大。

```sh
python3 -m pip install torch==2.9.0+cu126 torchvision==0.24.0+cu126 torchaudio==2.9.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install vllm==0.11.2 transformers==4.57.3 tokenizers==0.22.2 numpy==2.2.6 huggingface-hub==0.36.2
python3 -m pip check
python3 ../environments/check.py --profile vllm-sync
mkdir -p runs
python3 comparisons/trace_vllm.py "$MODEL" runs/device.json
python3 comparisons/read.py runs/device.json
```

沿用上面已下载的模型与 `MODEL` 变量。[脚本](./comparisons/trace_vllm.py)在独立进程内临时观察调度、输入张量、词表投影和回收。只写新文件。关闭前缀复用、异步调度与图捕获，固定 128 MiB KV 预算，另记初始化日志里实际选择的注意力后端。`at_ns` 是进程的单调时钟，读取张量引入同步。本次只核对顺序和取值，既没有客户端，也未测量生产时延。包内只附记录和采集程序，不含外部引擎、模型或驱动。

## 第 5–7 章　运算量、单轮耗时与显存预算

### 不用 GPU 复算整批工作

```sh
python3 costs.py
python3 costs.py 3:1 0:2 --model mini --project 3
python3 costs.py 4096:1 4096:1 4096:1 4096:1 --page 16 --pool-mib 1792
python3 timings.py
python3 -m unittest checks.test_costs
```

[costs.py](./costs.py) 默认从 [vLLM 记录](./results/vllm.json)还原 A 和 B，读到六行、20 对、两行词表投影。自己给出 `已有长度:本轮新增` 时，默认采用 Qwen3-1.7B，每条请求投影一次。可以改用 `--model mini` 或 `--model q25`，用 `--project` 改变这一轮的投影行数。每层每头的分数数量与全模型矩阵 FLOPs 分列，逻辑字节按矩阵权重和旧 KV 各读一遍估计。页数按每请求独占、旧页刚好覆盖有效历史计算。上面的第三条还差四页。把页长换成 1 会发生什么？

[timings.py](./timings.py) 读取[普通前向](./results/qwen3.txt)和[图重放](./results/graph.txt)的原始数据。每行一份 JSON，时间单位为 ms，内存单位为字节。普通前向先记录设备和短请求对照，随后每种形状正序、倒序各一行，`spec` 的每项是请求数、历史长度、新增长度。`ops` 是另一次带追踪的操作，内外层调用可能嵌套。汇总程序合并同一形状的有效样本，分位数用 `inclusive` 线性插值。峰值增量取各轮 `peak - live` 的最大值。未通过预检的组没有计时样本。图重放记录中，普通前向和图重放各自使用同一份记录内的 `d1x128` 中位数校准预测。输出的偏差带正负号，正值表示高估。

### 在本机重测连续 KV 前向

需要支持 BF16 与 PyTorch Flash SDPA 的 NVIDIA GPU。参考机为 RTX 4060 Laptop，WSL2、驱动 566.26。即使只测长度为 128 的历史，仍需约 4 GiB 或更多空闲显存。模型文件约 4.1 GB，另留主机内存。使用独立 Python 3.12 环境，按需下载公开权重。这里用的 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) 与前面 Qwen2.5 的分词器和权重不通用。

```sh
python3 -m pip install torch==2.9.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install transformers==5.5.3 tokenizers==0.22.2 numpy==2.2.6 safetensors==0.7.0 huggingface-hub==1.14.0
python3 ../environments/check.py --profile qwen3-gpu
export Q3="$HOME/models/qwen3-17-course"
hf download Qwen/Qwen3-1.7B \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir "$Q3"
mkdir -p runs
python3 measure.py "$Q3" runs/short.txt --case d1x128
python3 timings.py runs/short.txt
```

[measure.py](./measure.py) 核对[七份文件的散列](./cases/qwen3.txt)后离线加载。参考机有可选 C++ 扩展跳过加载的提示，实验用 PyTorch 的 SDPA Flash 路径。无法使用这一后端时程序会报错。先读 `comparison`，它用三个短请求比较[连续执行器](./engine/qwen3.py)和 Transformers 按请求整段重算的分布与逐层 KV。阈值是本实验对粗大偏差的报警线，检查具体数值和最高分编号后再解释时间。

```sh
python3 measure.py "$Q3" runs/sweep.txt
python3 replay_graph.py "$Q3" runs/graph.txt
python3 timings.py runs/sweep.txt runs/graph.txt
```

`--case` 可重复指定。`d4x1024` 是四条旧长度 1024 的解码。`two` 与 `skew` 固定总长，前者只拆组，后者改变长度。`mix4` 和 `split4` 处理相同输入。`last`、`all` 和 `chunk32` 对照投影与分块。`--chunk` 只影响计时前的历史准备。默认 `--reserve 512` 为本次前向在 KV 之外留下 512 MiB。显存紧张时调大预留、减少输入和准备分块，计算条件未满足时保留跳过记录。预检不能保证申请一定成功。

[图重放](./replay_graph.py)另起进程，固定六种输入，每对交换先后次序，默认每组 16 对，预留 768 MiB。启动和捕获都在计时外。新版程序在首次重放前用 NaN 填满输出与本轮 KV 写入区，再与普通前向逐元素比较。随包的原始计时记录早于这项补强，重放后的相等检查已经执行，额外的覆盖检查单独运行。两份程序都只创建新记录，复跑请换文件名。程序不推进真实请求队列，不采样回传，也没有用图重放时间代替服务吞吐。

### 单独比较分块、合批前后的数值

```sh
python3 precision.py "$Q3" runs/precision.txt
```

[对照程序](./precision.py)不测耗时。打开[保留的结果](./results/precision.txt)，先找 `last` 与 `chunk32`，再找两组 `mix` 与 `split`。同一行中，`layer0_changed_elements` 记录按输入次序拼回后第一层各处逐元素不相等的数量。`q_input` 是归一化后的投影输入，`q_projection` 是线性层输出，`q` 是按头归一化后、旋转之前的查询。`attention` 取自输出投影的输入。

`max_tv` 在需要投影的行中取最大总变差距离。`suffix_kv` 按组记录本轮新增 KV 的整体和逐层相对二范数差，以合批或整段为分母。检查前用 NaN 覆盖本轮写入区。比较 `bf16-flash` 和 `bf16-math` 时更换注意力实现。`fp32-math` 仍用数学实现，每次使用时将同一份权重转换为 FP32，另需容纳临时转换的权重。三个设置都在各自内部比较两种安排，FP32 不能恢复检查点中原本不存在的有效位。

## 第 8–12 章　分页存储与跨请求共享

### 自己维护页池、前缀索引与缓存

以下实验只用标准库。可以先让自己的分配器处理操作序列，逐步观察每次提交和回滚。`--input` 输出页长、页数与事件，不调用参考分配器。将自己的逐事件快照写成 JSON 数组，按下列方式检查。

```sh
python3 storage.py private --input
python3 storage.py private --check my-private.json
python3 storage.py retry
python3 storage.py pinned --json
python3 prefix_tree.py
python3 retention.py ABABCDABAB
```

每项快照包含 `published`、`staged`、`reads` 三张表，按身份给出已发布、待发布、读者持有的完整逻辑序列。没有对应身份时用空对象。另有 `free` 表示空闲页数、`copies` 表示本步复制尾页的次数、布尔量 `refused` 表示本步是否拒绝申请。`--json` 可查看参考输出。检查器按这些轨迹的分配约定核对逻辑内容、容量和复制量，允许物理页号不同。它看不到实现内部每一个槽，仍需用新查询消费所写的历史。

`private` 从独占追加开始。`serial` 和 `overlap` 对照两次准备之间是否已提交，`retry` 在不足时撤销并重试，`pinned` 多保留一个读者。`prefix_tree.py` 把整页组成的压缩前缀树接到同一页池。`retention.py` 另取两个等大缓存槽、四种独立对象，比较在线规则和知道整个序列时的最优代价，可以替换末尾的访问串。使用 `python3 retention.py --tree` 则改成一次性给两条共用首页的路径分配空间。对照先追加一项和直接续写，观察末行重算如何改变从零到三页的最大收益。

### 用 Python 检查地址、归约和回收

```sh
python3 pages.py
python3 page_query.py
python3 pages.py --trace AAABCDCBCB --lead 0
python3 -m unittest checks.test_pages
```

[pages.py](./pages.py) 使用[页管理器](./engine/pages.py)移动中间页，抹掉旧内容再读。接着用包内[三条设备路径](./results/paged.txt)与[前缀和分支记录](./results/prefix.txt)重算时间和实际送入的行数。最后两项实验使用给定参数模拟缓存替换和在途复制。A、B、C、D 的未命中开销与传输耗时是为了手算设置的，`--trace` 只接受四个字母，`--lead` 的单位是毫秒。

[page_query.py](./page_query.py) 把[第一个头的记录](./results/head.json)交给[分块归约](./engine/reduction.py)。看最后两行。交换完整的两页，33 项全部可见时输出是否变化？保持查询不动，改成只取前 17 个位置，此时两次看到了哪些键？也可以换掉某个键或值，在副本上用 `--file runs/edited.json` 读回。

[六项检查](./checks/test_pages.py)包含整页尾长、页号排列、写入顺序、读者未结束、迟到的完成通知与空段归约。它们不要求固定的设备速度。

### 在设备上重新采集

仍用第 6 章下载的 `Q3` 和同一份权重。计算程序在新进程中直接使用 FlashInfer。为了使用已核对的版本组合，切回前文第 4 章的 `vllm-sync` Python 3.12 环境，在该环境里补充以下依赖。这里不启动 vLLM 服务，也不需要 Qwen2.5 的权重。如果已有第 6 章的环境，请将它单独保留，两边的 Transformers 版本不同。

```sh
python3 -m pip install flashinfer-python==0.5.2 apache-tvm-ffi==0.1.16 ninja==1.13.0 safetensors==0.7.0 huggingface-hub==0.36.2
python3 ../environments/check.py --profile pages-gpu
nvcc --version
```

参考机使用 Linux x86_64、CUDA Toolkit 12.4.131 和 PyTorch 2.9.0+cu126，GPU 为 RTX 4060 Laptop，sm_89。第一轮可能需要编译扩展，需有兼容的 CUDA 头文件、nvcc、C++ 编译器和可写缓存。指向本机安装的 Toolkit，按设备设置编译目标。下面示例让工具自行检测可见的 GPU。在参考机上还可以指定 `FLASHINFER_CUDA_ARCH_LIST=8.9`。页长 16，BF16，FlashInfer 使用 `fa2`，连续对照要求支持 PyTorch 的 Flash SDPA。

```sh
export Q3="$HOME/models/qwen3-17-course"
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=2
mkdir -p runs
python3 page_query.py --capture "$Q3" --file runs/head.json
python3 page_device.py "$Q3" runs/small.txt --case short --case d1x128
python3 prefix_device.py "$Q3" runs/prefix.txt
```

[设备执行器](./engine/device_pages.py)让同一个 [Forward](./engine/qwen3.py) 在不同的 KV 实现间切换。`Store` 持有各层缓冲区，`Batch` 构造本轮读写坐标。`direct=False` 先收集再执行 SDPA，`direct=True` 把页表交给 FlashInfer。`append` 输入各请求已知的完整编号序列，只计算尚未进入页表的部分。调用者保证已有前缀相同，函数不会重新分词或校对前缀。完成后才提交各条新表。要换读取实现，可以保持 `write`、输入行顺序和预留不变，先核对下一个输入的输出，再比较时间。

[采集程序](./page_device.py)先在相同历史上比对本轮 logits 和新增 KV，随后轮换顺序计时，另测迁页后相同后继输入的输出。`layer_ms` 是首层独立调用，`forward_ms` 是完整前向的 CUDA Event 样本，`plan_wall_ms` 仅是已有索引下的计划主机时间。`move_exact` 比较直接分页迁移前后，`followup_tv` 比较直接分页与连续对照。两种缓存同时驻留并另留空间，未通过预检的配置只记录跳过原因。采样程序要求输出路径尚不存在。

[前缀程序](./prefix_device.py)使用真实公告和两条城市名分支。`cases` 的冷、热对照从准备模型输入计时到同步完成，未计分词与查找。`records` 保存两种写入顺序和写完城市名时的页号。注入错误只覆盖较早写入者的一个位置。实际分支按照相同切分独立运行的结果用作对照。

完整设备扫描和本地复算可接着运行以下两条命令。`--results` 从同一目录取 `paged.txt` 和 `prefix.txt`。显存不足可以给第一条追加若干 `--case`，例如 `--case d4x1024`。

```sh
python3 page_device.py "$Q3" runs/paged.txt
python3 pages.py --results runs
```

要单独验证四条 4096 项历史的容量，运行 `python3 page_capacity.py "$Q3" runs/pool.txt`。它只建一份分页历史，每次每条追加 256 项，最后两轮分别计算 4097、4098 项时的末行。对照[单路径记录](./results/pool.txt)中的剩余页数与 `peak_increment`。峰值从创建页池之前起算，既有权重和工作区已扣除。这个单独的进程没有测量延迟。

这里由程序给定本轮的成员、输入和追加顺序。没有网络、持续到达的请求队列或跨机器缓存。读回已保存的样本与在自己机器上采集结果可以分别进行。

## 第 13–16 章　让引擎选择每轮成员

### 从一次选择追到它的后果

```sh
python3 decisions.py rows
python3 decisions.py progress
python3 decisions.py turn
python3 decisions.py pairs
```

`rows` 从两份段长得到分页参数、投影行和输出身份。`progress` 复用引擎的策略接口，比较固定优先级与优先补短历史，检查重复状态。`turn` 从 200 页实测的第十一轮起点提出三个方案，只有第一个在设备上实际执行过。`pairs` 用输入段和抢占记录分别求出有效注意力配对总数，再按每轮真正投影的行号，调用第 5 章的 `costs.py` 估算三类矩阵运算量。四条命令只需标准库。

### 从手排到可替换的调度策略

在本目录用 Python 3.10 或更高版本执行。前三条只需标准库。第一条用 [cases/serial.json](./cases/serial.json) 的固定序列，和 [cases/schedule.json](./cases/schedule.json) 的提示与到达表。策略得不到未来的编号。输出的每行依次为请求、绝对位置、输入编号、物理页和槽号。`emit` 每项为批内行号、请求、从 1 开始的输出序号和生成编号。

```sh
python3 run.py schedule
python3 run.py schedule --pages 6
python3 run.py schedule --pages 3 --policy wait
python3 run.py schedule --pages 3 --policy reserve
python3 run.py schedule --pages 3 --policy evict
python3 run.py schedule --pages 2
python3 run.py schedule --arrival 12
python3 -m unittest checks.test_schedule
```

先找第三轮页 3 的写入者。再检查三页状态，`wait` 在时刻 8 停滞，`reserve` 和 `evict` 分别处理 10、12 行。两页会拒绝 A，实验在入口停止。这里使用假设轮时。`--model` 使用前文 `torch-cpu` 环境逐层计算，无需另下权重。保存和复核使用同一份案例，若改变容量或到达时间，请同步修改独立检查器读入的案例副本。

```sh
mkdir -p runs
python3 run.py schedule --model --save runs/five.json
python3 checks/sync_pages.py cases/schedule.json runs/five.json --serial cases/serial.json
```

[调度器](./engine/scheduler.py)返回要撤销的请求和有序的输入长度。尝试把自己的 Python 函数传给 `engine.teaching.simulate(planner=...)`，或在 [serve.py](./serve.py) 中给 `drive` 传入同一函数。策略只读轮首快照。允许产生不同的轮次、页号和输出时刻。若要研究按需分配，可以先把抢占条件改掉，检查策略是否保证有人能先退出。教学版只在前一轮完全同步后作选择，不共享前缀。

### 不装 CUDA 也能复算实际运行

```sh
mkdir -p runs
python3 observe.py results/room.json results/rebuild.json results/stream.json
python3 observe.py results/rebuild.json --turn 8
python3 observe.py results/collect.json results/release.json
python3 observe.py results/interrupt.txt results/bracket.txt results/extra.txt --streams
python3 observe.py results/spaced.txt results/low.txt
python3 observe.py results/high.txt results/tight.txt results/windows.txt
python3 pressure.py > runs/curve.json
```

`observe.py` 用标准库从输入、到达、暂停和交付重建每条请求已知及已算区间，核对页表、来源行与回收。`--turn` 从 1 开始。`--streams` 分请求打印首个编号的等待、最长间隔及其结束序号，单项输出没有相邻间隔。若所有获得输出的请求都只有一项，汇总的 `gap_ms` 同样显示 `None`。同一请求的相邻两项同时交付时则有一次值为零的间隔。显示的数字还会按毫秒取舍小数位。`rows` 含重算，`again` 是其中重复的行数，`evictions` 是受害请求次数。`active` 和 `batch` 分别是已接收且未完成数峰值与实际入批数峰值。`first_ms` 是最久的首次等待，`gap_ms` 是所有流中最长的相邻交付间隔。`ms` 计到最后一轮完成，含开始投放和排空。`pressure.py` 只解析两份指定的按到达顺序运行，另算追平旧进度前的重复行与本轮首次受页数限制的申请。

短请求记录是单行 JSON。`spans` 依次列请求、原有历史长度、新行数。`tables` 是退出前有内容的页表，`free` 是退出后空闲数。`score` 是来源行、请求、目标位置和对数概率。`delivered` 是请求、输出序号、进程内交付时刻、文字增量。核对模式另存 `launch` 的设备输入和索引，以及 `compare` 中同前缀独立前向的总变差、逐层 KV 相对差。`mismatches` 每项是位置、两边的最高分编号、参照前两名的分差、该参照对实际所选编号和最高分之差的绝对值。离线检查能核对记录的索引，不能从统计量恢复 GPU 内的所有数值。

### 在 GPU 上运行自己的文本和页池

沿用上节的 `pages-gpu`、CUDA 工具和 `Q3`。一张页 16 个位置。先从 [library.json](./cases/library.json) 的两页实验进入，`room` 改为四页，`collect` 在相同页池中收集后调用 SDPA。输出文件必须尚不存在。

```sh
mkdir -p runs
python3 serve.py "$Q3" runs/stream.json
python3 serve.py "$Q3" runs/rebuild.json --audit
python3 serve.py "$Q3" runs/room.json --pages 4 --audit
python3 serve.py "$Q3" runs/collect.json --gather --audit
python3 serve.py "$Q3" runs/release.json --case cases/recycle.json --audit
python3 observe.py runs/rebuild.json runs/room.json runs/release.json
```

另存一份请求文件，用唯一身份作键。`at` 为计划发出毫秒，`text` 为纯文本，`limit` 为正整数生成上限。可选 `score` 给出从 1 到提示长度减 1 的目标位置，`cancel_after` 指定在已有可见文字的条件下收到多少个编号后取消。`--eos` 允许按模型 EOS 提前退出。按生成上限单条也放不下的请求会拒绝。时间从分词和加载完成后开始。生成调用不经过网络。

默认每轮最多 12 行、单条最多 8 行，按需分配，必要时抢占。替换 `--rows`、`--chunk`、`--pages` 或 `--policy reserve` 可观察谁先开始。`--policy wait` 如果不能推进会终止并打印快照。`--audit` 限定能接纳的每条历史不超过 128 项，计算所有词表行并运行独立前向，不能拿它的时间比较性能。运行失败会留下未完成的文件，换名重试。观察一步时优先保留和比较尚未分叉的前缀。

### 固定到达，测量解码干扰和容量

```sh
python3 bench.py "$Q3" runs/interrupt.txt interrupt --rows 2050 --chunk 128 512 2048 2048 512 128
python3 bench.py "$Q3" runs/extra.txt interrupt --rows 2050 --chunk 64 256 1024 1024 256 64
python3 bench.py "$Q3" runs/bracket.txt interrupt --rows 2050 --chunk 128 256 512 512 256 128
python3 sixth.py "$Q3" runs/sixth.json
python3 bench.py "$Q3" runs/pilot.txt steady --groups 2 --gap 50
python3 bench.py "$Q3" runs/spaced.txt steady burst --gap 1000
python3 bench.py "$Q3" runs/low.txt steady burst --gap 250
python3 bench.py "$Q3" runs/high.txt steady burst burst steady --gap 32
python3 bench.py "$Q3" runs/tight.txt steady --gap 32 --pages 200
python3 bench.py "$Q3" runs/windows.txt conv code
```

`interrupt.txt` 用于第 15 章的交付时间线，`bracket.txt` 复查 256 及相邻两档。`extra.txt` 保留另一组试探。尤其留意 64 行上限，它也会把两条短提示各切成两块。长提示来得更晚，处理到后面两条短请求已经退出，全部工作用了 41 或 42 轮。它无法单独反映只切分长请求的影响。

`sixth.py` 默认读课程的 `results/interrupt.txt`，固定前五个生成编号，投影两行，比较是否加入长请求和加入多少行。若给 `--record runs/interrupt.txt`，先确认各次前五项一致，且是同一模型和三个固定输入。计时和复算各自独立。`bench.py` 生成 JSON Lines，首行为模型环境和原始 19 个编号。每个请求从第 `(3*i) % 19` 项起循环，后续每行记录一份计划和实际执行。`jobs` 三项为计划发送毫秒、提示长度、固定生成数。发起者与调度器在同一进程的不同线程。`arrivals` 保存请求、实际发出、实际接收和此时已完成轮数。所有墙钟量均以毫秒记。`stream_ms` 是 CUDA 事件间隔，可能包含主机准备造成的空隙。

默认容量 600 页，BF16 KV 占 1050 MiB。另有约 3.2 GiB 权重、128 MiB 工作区和临时张量等。程序预留 512 MiB 余量做启动前检查，不能保证各种行预算都不会耗尽显存。先试较小行数、页池和分组数。单条长度放不下时请调大页池或换输入，不要把未跑完的样本计入输出率。首次编译可能额外耗时。

[Azure 输入摘录](./cases/azure.json)来自 Microsoft [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md)，遵循 [CC BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/LICENSE)。只取两个文件开头各十二行数据，时间改为相对第一行的毫秒，原始长度不变，未附原文。原文件路径、版本和摘录摘要见 JSON。数据工作见 Pratyush Patel、Esha Choukse、Chaojie Zhang、Aashaka Shah、Íñigo Goiri、Saeed Maleki、Ricardo Bianchini 的 [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)，ISCA 2024。

## 第 17–20 章　在线决策与策略比较

### 只用标准库重建调度判断

```sh
python3 unknown.py
python3 tenants.py
python3 online_lab.py
python3 experts.py
python3 expert_cost.py
python3 partition.py
python3 compare.py small
python3 compare.py predict
python3 compare.py evaluate
python3 policy_trace.py --steps
python3 intervals.py
```

- [第 17 章](./unknown.py)枚举单槽次序并用隐藏长度驱动在线选择。把 A 的长分支复制多次会改变条件均值。分段部分是二倍时间片、单条上限恰为二的幂的版本，容量按当步也计入。
- [第 18 章](./tenants.py)逐事件返回累计服务、虚拟计数、等待者和两个槽的解码进度。对照 [tenants.json](./results/online/tenants.json) 中 `busy`、`back` 和 `noLift`。末尾的一槽实验换成命中优先，分别检查老化和等候阈值。
- [第 19 章](./experts.py)读 [routes.json](./results/online/routes.json)，以真实路由重排行，标量函数只检查分派和归并。第二行结果中块长 8，代码共 256 个非空组。用 [partition.py](./partition.py) 改变连续层组的额外时间和禁用边界，再和全部分界的穷举比较。这里的毫秒数是假定值。
- [第 20 章](./compare.py)先运行 `small` 复现五页的 35 和 34。再用 `predict` 单读 [fit.txt](./results/online/fit.txt)，为每种策略重排批次。`evaluate` 用 [test.txt](./results/online/test.txt) 核查预测，`/new` 单列有序历史与段长、投影数均作为整体未见的形状。误差为预测减实测。`fallback` 是查表缺档的轮数，直线不需要查表。[`policy_trace.py`](./policy_trace.py) 末行生成[交互图数据](./results/online/panel.json)。`--steps` 另列有序提案首个变化和忽略排列后的首次分配变化，展开线性时钟的第 151–156 轮。

这些命令均不读取本机模型。时间单位为毫秒，小例除外。`ttft` 是首个生成编号相对计划到达的平均等待，`flow` 是所有请求流时间之和，`gap` 是最大相邻编号间隔，`window` 是前 1000 ms 交付项数，`end` 是末次交付。`queue` 为轮首按计划到达计算的未完成峰值，`extra` 为超出一次完整输入的行数，`peak` 包含轮内释放前的页。没有字符和网络延迟。两种记录均沿用第 16 章的 JSON Lines 格式。

### 从调度理论到仿真

[online_lab.py](./online_lab.py) 用 [compare.py](./compare.py) 的重放器，先把行预算缩到 1。FCFS、SJF、SRPT、LAS、MLFQ 的总流时间依次为 20、19、13、14、15。SJF 和 SRPT 读取作业长度。再把长度留给驱动器，只看已产生的输出，比较试探与按条件均值决策。租户实验使用第 10 章的可复用长度，只给 A 预装一份独占历史。前八次完成时，按新增行计量会得到七条 A 和一条 B。改变 B 的到达时刻能分开抬升和实际服务。

[`tenants.py`](./tenants.py) 还会打印只为当前轮预留容量的对照。两条等待队列持续非空，检查第 11 和 22 轮结束时的计数差，区间服务差达到 45。这个变体没有沿用整组峰值预留。

[intervals.py](./intervals.py) 按运行、请求身份与输出序号对齐间隔。在代码窗口的九次实测中，2539 轮、2493 个相邻间隔，每一对都来自连续两轮。程序还会列出请求 11 首次失去历史与首次交付的轮次，并按请求比较查表预测和按到达顺序第二次实测的完成时刻。复算时会核对 [gaps.json](./results/online/gaps.json)。查看另一轮完整采集时可用 `python3 intervals.py --dir runs/online --output runs/online/gaps.json`，沿用给定负载与运行次数，不会覆盖书中记录。

### 由路由选择层组，再实际执行

[expert_cost.py](./expert_cost.py) 以短文末三行的路由构造解码对照。合并每轮专家的输入，再减掉原来就要执行的组。对齐到 8 行只是假设，权重读量与矩阵工作量分开计算。

另在 [torch-cpu](../environments/README.md) 环境中运行 `python3 layered.py`。无需模型下载。[两层与六层执行器](./layered.py) 依次检查整段、分块、层间恢复、丢弃重算与续写。六层实验把固定解码轨迹与提示路由交给分组算法，再实际按分界执行。结果为 22、26、16 个非空专家组，和均分时的 16、32、16 比较。组数只用于检查分派，不能读成实测轮时。程序固定种子并打印最大绝对误差，换权重或输入后请比较对应的完整前向。

### 自己采集路由或测量策略

路由复采只需 CPU 与 `pages-gpu` 中同版 Transformers、PyTorch。将 `MOE` 指向 [Qwen3-30B-A3B 固定版本](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) 的目录，准备 `config.json`、`tokenizer.json`、`model.safetensors.index.json` 和第一个分片 `model-00001-of-00016.safetensors`。程序只映射需要的张量。首层 BF16 权重转 FP32，比较整段与 16 项分块，保留前八项归一化系数、两次专家编号和集合差异。不同环境的近并列选择可能不同。

```sh
python3 route_probe.py "$MOE" > routes.local.json
```

设备实测另用第 16 章的 `pages-gpu` 和 `Q3`（Qwen3-1.7B）。512 页约 896 MiB，另需模型、工作区和临时张量。先准备新的输出目录。先运行前两条实验命令保存自己的预测，再采集未参与拟合的负载。

```sh
mkdir -p runs/online
python3 policy_device.py "$Q3" fit runs/online/fit.txt
python3 compare.py predict --dir runs/online --output runs/online/prediction.json
python3 policy_device.py "$Q3" test runs/online/test.txt
python3 compare.py evaluate --dir runs/online
python3 policy_trace.py --dir runs/online --steps
```

[`policies.py`](./policies.py) 中 `Planner` 只能读取本轮就绪视图，无真实停止长度。采集和仿真都要接入相同的规则。替换时保留一种原策略，比较时先对齐请求身份，再看第一个不同的分配。调度若停滞或请求被拒绝，应先查容量与进展，不能使用中断文件比较速度。把这两个测试窗口用于修改策略后，应另选未见窗口进行新检验。

[代码窗口](./cases/later.json)沿用上节 Microsoft Azure 数据的署名和许可，取代码 CSV 第 13–24 条数据，时间改为相对第 13 条的毫秒，摘要按这些原始数据行转 LF 后计算。没有缩短请求或使用原始文本。`wave` 是独立的固定合成负载。

## 第 21–23 章　长历史的表示与读取

运行 `python3 state/read.py` 读取 Qwen3 的逐头对照、固定输入与自由生成记录。`python3 state/selection.py` 对照三种选页方案，`python3 state/competition.py` 回到引擎中第 152 轮的页竞争。以上只用标准库。

要沿实现读，第 21–22 章的 [Layer.read](./state/collect.py) 接在 [Qwen3 前向](./engine/qwen3.py) 的每层注意力调用处。`python3 state/check.py` 在 CPU 验证量化打包和选页的反例。第 23 章先用 `python3 state/latent.py` 检验 MLA 代数，再用 `python3 state/mla_pages.py` 把 [MLA 读取器](./engine/latent.py) 接到原页池，换页后重查各头结果。见[运行环境与实测边界](./state/README.md)。

## 第 24–27 章　混合模型的历史恢复与快照放置

`python3 recovery/window.py` 追踪滑动窗口的输入，`python3 recovery/boundaries.py` 核对分支与共同边界，`python3 recovery/snapshots.py` 对照穷举、区间动态规划和单调凸包。用 `python3 recovery/analysis.py` 复算后缀误差与计时表。四条命令只用标准库。Qwen3.5 逐层故障注入和分组重放见[实验说明](./recovery/README.md)。这些程序单独控制模型调用与快照。`serve.py` 仍运行 Qwen3 同步分页路径，未接入量化页替换、MLA 或混合模型的在线恢复。

## 第 28–31 章　异步调度与执行记录

标准库可运行 `python3 inflight/orders.py`、`python3 inflight/ledger.py` 和 `python3 inflight/replay.py`。CPU PyTorch 环境下用 `python3 inflight/window.py` 让两批工作反序完成，`python3 inflight/evidence.py` 显示五份记录的末行编号。加 `--reveal` 后可以定位超出容差却被舍入为零的那次写入。再到[实验说明](./inflight/README.md)核对后继查询、设备写入与批次差异。

## 第 32–36 章　采样、搜索与结构化生成

[这一组实验](./decoding/README.md)可以从 `python3 decoding/condition.py` 开始。先看相同的合法文本在两种生成规则下各占多少概率，再核对词表、解析栈和束搜索的父行。`python3 decoding/sensitivity.py` 直接用随包保存的完整分数复算第 30、32 章的分歧概率与 Top-p 截断，`python3 decoding/parser.py` 输出词元 788 的调用栈，`python3 decoding/controls.py` 检查改动后的实验记录能否被拒绝。以上命令只用 Python 标准库。`python3 decoding/branches.py` 需要 CPU PyTorch，实际调用两层模型和页池。重新采集 Qwen3 分数需要本地权重与 CUDA。

## 第 37–45 章　投机解码

[概率校正、树形验证与双模型计时](./speculation/README.md)共用一个[逐行验证器](./engine/speculative.py)。运行 `python3 speculation/laws.py` 和 `python3 speculation/timing.py` 即可用标准库从序列概率查到真实请求的逐轮进度。用 CPU PyTorch 运行 `python3 speculation/rounds.py` 和 `python3 speculation/tree.py`，验证拒绝之后读出的下一行。

## 第 46–49 章　推理时计算与工具恢复

[多次采样、剪枝与预算](./quality/README.md)使用同一份可以独立判分的真实候选表。用标准库运行 `python3 quality/coverage.py` 和 `python3 quality/allocation.py` 比较覆盖、选择与按时交付。用 CPU PyTorch 运行 `python quality/resume.py`，在页池中暂停两条分支，核对取消、回执、重算和下一行。

## 第 50–51 章　跨模型的预测与交付

从[两份配置](./transfer/case.json)或 `python3 transfer/forecast.py` 开始。先保留对工作量和单步时间的预测，再按[实验说明](./transfer/README.md)打开计时和路由记录。嵌入、视觉特征、固定步数去噪与交付记录可以分别复算。所有复算只需 Python 标准库，重采原始观测时再按需选择模型。

## 综合实验与独立研究

[研究手册](./research/README.md)把验证行与物理页、单步和序列概率、采样与交付放回同一组实验。用 `python3 research/joint.py`、`python3 research/drift.py` 和 `python3 research/release.py` 复算，再用 `python3 research/verify_batch.py` 对照两层 CPU 模型的提交和后续预测。另有适合自选输入的配对检查工具。
