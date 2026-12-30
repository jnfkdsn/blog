# 分布式推理系统 · 两进程生成

[第 1–5 章](https://jnfkdsn.github.io/blog/book/courses/distributed-inference/) · [第一专题实验包](https://jnfkdsn.github.io/blog/examples/labs/distributed-inference.zip)

解压后进入 `examples/distributed-inference`。按需要选择下面三种用法。所有采集都写到新的输出目录，已有目录不会被覆盖。保留 Python 的断言检查。随包只有程序和可读记录，没有模型、个人输入、二进制张量或本地环境。

## 回读一条真实续写

Python 3.10 或更高版本，仅用标准库。在没有多卡、也没有安装框架的环境中可以直接运行。

```bash
python3 read.py
python3 read.py fixture --layer 0
python3 read.py heads --layer 0
python3 read.py all
python3 capacity.py
```

默认读取 `results/qwen.json`。先看 `free` 中实际送回的编号。前缀从 27 项增长到 30 项，依次选出 576、3538、702、264。`fixed` 每次输入独算参照上一步的选择。`gap` 来自完整参照词表，`error` 是完整词表最大绝对 logit 差，`TV` 是总变差。指定 `--layer` 显示该层两片键值、注意力残差和整个块输出的相对二范数误差。两种残差输出均报告两侧较大值。`heads` 翻转了第一层一侧的旧头，第二轮 TV 约为 0.034，而四次选词都没有变。

回读程序检查输入、下标范围、候选、调用次数和字节，重算小模型局部相加。层误差与全词表距离取自采集时的逐项比较。要独立重算距离，需要运行下方的完整采集。`capacity.py` 另用假设的四卡预算推算页数，和本机内存无关。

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

程序只处理一个请求，最多 128 个输入编号，固定选择 1–16 次，默认 4 次，不遇 EOS 提前停止。限定两个工作者、一维 TP、无滑窗、无量化、非空词表分片、连续追加。`sum_input_bytes` 只统计每秩求和的输入，不含候选和链路开销。`rss_peak_kib` 是装载前、装载后、模型执行结束时的进程累计峰值。`one_cat_bytes` 是单层追加时输入和输出张量的合计字节。页池和四卡容量均为分析算例。

若本机报 Gloo 初始化超时，先看两个工作者中最早的异常、模型目录和回环接口。Linux 默认 `GLOO_SOCKET_IFNAME=lo`。程序有 60 秒组超时和 240 秒工作进程对超时，`layouts.py` 组超时为 45 秒。慢速存储上可在启动程序中调整等待上限，重试请使用新目录。
