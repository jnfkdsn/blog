# vLLM 推理引擎与编译实现

第 1–4 章共用一套程序。以下命令在 `examples/vllm` 下运行。可以先读留存记录，再决定是否需要安装 vLLM。

## 在 CPU 上检查推理记录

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
- 第 4 章查看异步输出、跨词元停止、HTTP 断连和重试。进程内事件按各自记录的顺序排列。对照 `stream/front.txt` 与 `stream/core.txt` 时先找 `uid`。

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
