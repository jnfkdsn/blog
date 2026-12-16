# 大模型推理原理 · 从单请求到混批返回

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

## 用两层模型执行后两章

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

## 选做两项 GPU 对照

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
