# 残差传播与层间读取实验

《Transformer 与现代语言模型》第 34–35 章。解压语言模型实验包，在其中的 `language-models` 目录或 blog 仓库根目录运行。读者不需要下载完整模型。

```bash
cd examples/language-models/depth
python -m venv /tmp/lm-depth
source /tmp/lm-depth/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python mix.py
python attnres.py
```

实测 Python 3.12.4、PyTorch 2.7.1+cpu。已有环境时可直接运行两个脚本。在 CPU 上用双精度推导和检验，再单独用 BF16 检查一次合并时的舍入。

## 检验两个数学判断

- [mix.py](./mix.py) 先关闭分支，比较重复直接传递后的两条流，再让系数随输入变化，对照自动微分与中心差分。把 `gap` 从 4 改成 16，观察第 20 轮行偏差和列偏差为何相差很大。[参考结果](./results/mix.txt)
- [attnres.py](./attnres.py) 先让两份更新和为零，再在八个相互依赖的子层上，分别用全部候选和两阶段计算。`size=3` 会留下不满的末块。程序另计末端读取，输出最大前向误差、最终损失对所有参数及输入的梯度误差、相对逐层读取的末端向量距离。[参考结果](./results/attnres.txt)

## 读取 DeepSeek 检查点的局部权重

[checkpoint.py](./checkpoint.py) 可选。`--fetch` 使用 curl 从公开仓库下载清单中的字节范围到当前目录 `.cache`，不执行仓库中的模型代码。按模型各自的许可使用。下载以后省略 `--fetch` 即离线复算，也可用 `--local /path/to/shards` 指向同版本的本地分片目录。若网络或镜像不支持字节范围，使用已有结果即可。

```bash
python checkpoint.py v4 --fetch
python checkpoint.py v3 --fetch
```

| 固定版本 | 取用范围 | 核对 |
|---|---|---|
| [V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1) | [5 段共 1589356 字节](./v4.json)，「下雨了」不带特殊符号的 55358、429 两行嵌入和首个注意力的混合参数 | [读写与矩阵](./results/v4.txt)，`C` 行为来源、列为去向 |
| [V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb) | [15 段共 229376 字节](./v3.json)，指定编号的主干和辅助嵌入及输出行、末端归一化、拼接投影首行 | [第 36 章的共享参数核对](./results/v3.txt) |

清单偏移从分片第一个字节算起，含文件头。每段按长度和 SHA-256 核对。`v4` 用 CPU FP32 展开计算，谱范数转双精度求解。二百轮归一化只用作比较。`v3` 检查对应参数行，不运行辅助块。末位浮点数可能随平台略有差异。
