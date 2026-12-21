# 图像、声音与全双工交互

第 38–40 章的七个实验。从解压后的 `language-models` 目录或 blog 仓库根目录进入下面的子目录。每项都有固定输入和随包结果。前三个程序只用 Python 3.10 以上的标准库。

```bash
cd examples/language-models/multimodal
python grids.py
python sound.py
python duplex.py
```

| 程序与记录 | 可以改变什么 |
|---|---|
| [图像坐标](./grids.py) · [记录](./results/grids.txt) | 改变长宽比，比较 Qwen3.5 的追加坐标。再把 DeepSeek 的图横竖调换，比较特征数和换行占用。最后按分量编号核对 Gemma 的像素重排。输入尺寸已符合例中的预处理条件。 |
| [声音表示](./sound.py) · [记录](./results/sound.txt) | 改变 Mel 帧数，比较整段卷积和分块卷积的输出行数。替换两本字典里的数值，看逐级量化和联合搜索什么时候会选出不同组合。 |
| [听说与播放](./duplex.py) · [记录](./results/duplex.txt) | 先按麦克风采样点编号核对首段补零与下一段的衔接。再把改口时刻移到窗口末尾，分开计算模型尚未收到的输入和设备尚未播完的声音。用 `old` 和 `new` 标记两次前向的结果，比较解除停止后是否先接收新输入。控制符取自显式模式下的部分状态转换，程序不运行真实解码器。时间均为设定值。 |

## 复算音画位置

后四个实验在 CPU 上运行。为避免可选 GPU 扩展改变实现，建议在新环境中使用 Python 3.12。随包记录来自 PyTorch 2.9.0+cu126 的 CPU 路径，下面可直接装 CPU 版本。浮点数末位可能因平台而异。

```bash
python -m venv /tmp/lm-multimodal
source /tmp/lm-multimodal/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.8.1 tokenizers==0.22.2 huggingface_hub==1.14.0 safetensors==0.7.0 pillow numpy jinja2
python omni.py
python quantizer.py
```

[音画对齐程序](./omni.py)用两秒正弦信号计算特征。只改变后一秒的振幅，比较前 99 帧的原始功率与截断后的输出。检查 1 到 1,000 个 Mel 帧对应的编码长度。再给定一个四组画面的网格，调用固定版本的占位符展开和位置函数，逐行核对排序与三轴坐标。这里省去了分词和模型前向，无需下载权重。[结果](./results/omni.txt)中的字母表示音频行与视频行。

[量化梯度](./quantizer.py)只依赖 PyTorch，用两本标量字典和固定重建目标。将[各项梯度](./results/quantizer.txt)与手算对照。把连续输入从 3.2 改为 3.1 时，预期前向读出不变，约束损失的梯度却会变。若修改程序中的数值，也需要相应调整手算断言。

## 用真实权重核对位置与监督

[图文程序](./vision.py)使用 [Qwen3.5-0.8B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。下载约 1.75 GB。模型以 FP32 运行，给权重、临时副本与求导留出数 GB 内存。如果之前已按第 29 章准备了同版本的五个文件，只需把 `preprocessor_config.json` 补到同一目录。

```bash
MODEL="$HOME/.cache/qwen35-recurrence"
hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  config.json model.safetensors.index.json tokenizer.json tokenizer_config.json \
  model.safetensors-00001-of-00001.safetensors preprocessor_config.json --local-dir "$MODEL"
python vision.py "$MODEL"
```

用 `--case position` 单独检查方图和宽图。每种追加方式都重新计算前缀，观察[记录](./results/vision.txt)中最高分词元相同的几次调用，其完整分布相差多少。在同一个模型实例中让两次预填充交错，再恢复原偏移，观察送到旋转编码模块的坐标。用 `--case answer` 查看左右颜色独立变化的八组图文对照、交换边缘色带的八次预测和一次反向传播。程序只为视觉合并器开启参数求导，不更新模型。

## 拆开语音输入和输出

[语音程序](./speech.py)按需读取 [Qwen3-Omni-30B-A3B-Instruct 的固定版本](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695)中的音频部件。外部权重按各自仓库许可使用，实验包只含[字节范围、校验值与解码配置](./speech.json)。需要支持 HTTP Range 的连接及较新的 curl。只有指定 `--fetch` 才会下载缺少的片段，已存在的文件也会核对 SHA-256。

```bash
CACHE="$HOME/.cache/omni-parts"
python speech.py "$CACHE" --fetch
python speech.py "$CACHE" --fetch --encoder
python speech.py "$CACHE" --fetch --encoder --decoder
```

第一条约取 8.3 MB，观察卷积层在第二个块变化后是否仍给出相同的第一块。第二条另取约 59 MB，加上卷积后的投影和第一个音频 Transformer 层，比较只传分段边界和显式掩码两种做法。除两秒样本外，还把第一块重复八次，用于跨越 104 行边界，结论仅限这个版本的 eager 计算。第三条另取约 432 MB，严格加载整个 Code2Wav。文件齐备后可去掉 `--fetch` 离线重做。若只读第 39 章，可以停在第二条命令。

[完整记录](./results/speech.txt)从 `codes` 开始比较整段解码、库函数分块解码和按实际长度拼接。输入是固定种子的合法码本编号，未运行 Thinker 或 Talker。先核对输出长度，再把同一时刻的样本相减。这个实验检验波形的依赖与连续性，不能评价语音自然度、生成质量或设备延迟。
