# 大模型推理原理 · 请求执行、推理性能与分页共享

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
