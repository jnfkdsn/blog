# 第 24–27 章　历史恢复、共同边界与快照放置

从 [重算末行与恢复窗口](https://jnfkdsn.github.io/blog/book/courses/inference-systems/recovery/targets.html) 开始。以下命令从实验包的 `examples/inference-systems` 运行。已有结果放在 `results/recovery/`。请把自己的运行结果放在其他目录，以便比较。

## 用标准库复算

```sh
python3 recovery/window.py
python3 recovery/boundaries.py
python3 recovery/snapshots.py
python3 recovery/analysis.py
```

- [window.py](./window.py) 分开指定要恢复的对象和保留值，检查拿到旧 KV 后只送入第 7 行能否继续。将 `sources` 改为 `(1, 1)` 就切换到共享键值。末尾的错误复用保留相同位置，改变了它所依赖的前缀。
- [boundaries.py](./boundaries.py) 含一个整数递推模型和独立的集合查找。前者在完整执行和分支执行之间核对后继。后者用显式交集核对 20,480 个输入。可删去一项原始输入，观察 `reachable` 中断在哪里。
- [snapshots.py](./snapshots.py) 可从 `direct` 开始读。接着比较 `place` 和 `linear` 返回的成本，再把两组位置交回 `direct`。整数实现使用 Python 的任意精度，前者适合小链，后者可处理更长的路径。不要带 `-O` 运行，断言是实验的一部分。
- [analysis.py](./analysis.py) 读取已保存的 `anchors.json` 与 `costs.json`。按前缀长度分别数出重放变长时矩阵误差下降而预测 TV 上升的相邻比较，逐项列出 408 项第 7 题。对五个候选位置同时检查指定最近起点的动态规划与穷举，再允许自由选择更早的起点。可修改 `freq` 并保持键不变，观察两个成本目标何时给出不同位置。对照[复算结果](../results/recovery/analysis.txt)与[在线成本矩阵](https://jnfkdsn.github.io/blog/book/courses/inference-systems/recovery/time.html)，分别确认保存、起点选择与总时间。

## 在本地权重上运行

使用[环境表](../../environments/README.md#lm-options)中的 `lm-hf581`，Python 3.12、PyTorch 2.9.0 和 Transformers 5.8.1。只跑 PyTorch 实现，不装可选的 FLA 与 causal-conv1d 内核。需要本地模型目录中的 `config.json`、`tokenizer.json`、`tokenizer_config.json`、权重索引与完整 safetensors 分片。程序只读取本地文件。实验包没有分发权重。

- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 为 CPU 路径，使用六个 PyTorch 线程。已有记录来自 Ryzen 9 7945HX。
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 可改用 CUDA。两者只加载文本模型，按原始文本补全，无图像、填充和对话模板。2B 的 [GPU 记录](../results/recovery/gpu/analysis.txt)来自 RTX 4060 Laptop GPU。运行 `python3 recovery/analysis.py results/recovery/gpu` 可用同一组请求核对它的时间表。

设 `MODEL` 是所选权重目录，`DEVICE` 为 `cpu` 或 `cuda`。计时默认预热一次、重复七次。以下写入单独的新目录。另一版提问 `colon` 只在 CPU 上收录，GPU 路径可省去此项。

```sh
mkdir -p runs/recovery
for task in compare costs anchors control colon
do
  python3 recovery/hybrid.py "$MODEL" --device "$DEVICE" \
    --run "$task" > "runs/recovery/$task.json" || break
done
python3 recovery/analysis.py runs/recovery
```

[hybrid.py](./hybrid.py) 里，`compare` 在 32、64、65 处复制状态，恢复时逐次只改一个字段。对每项后继记录 24 个解码器块的最大绝对偏差、分布距离和最高分编号。`native` 单独对照一整块 64 项。`replay` 检查从 32 恢复至 64 再输入同一项，并比较换用其他分块时的偏差。位置从 1 开始，层和数组下标从 0 开始。

`costs` 统计张量有效字节、同设备复制与重放。CUDA 在计时前后同步。计时不含模型加载、磁盘或网络传输。对角线只装入缓存，其余位置另做一次前向并投影末行。输出的时间矩阵只估计这段调用的代价，不能直接推算服务吞吐。

`anchors` 保存六组入口，以真实后缀重建各组状态。全长对照应复原矩阵、短卷积和提问后的分数。读每个样本的 `trials`，分别对比矩阵相对差、问题末行 TV、输入相同正确答案后的 TV 和贪心补全。仅每种前缀长度的第一题重复计时。入口字节是本次实际用到的片段大小，完整参照仍在内存。`colon` 保留另一版提问的诊断记录，输入也更换了一座城市。两套提示都经过调整，不能做独立评测。

`control` 把 408 项第 1 题的六组入口统一切成 344 行和 64 行。`whole` 使用整段，`keep` 保留前段全部状态，`matrix`、`conv`、`both` 分别在分界处清空矩阵、卷积或两者，`fresh` 则直接从空缓存处理最后 64 行。`tv` 和 `tv_vs_keep` 使用不同参照。可对照 [CPU](../results/recovery/control.json) 与 [GPU](../results/recovery/gpu/control.json) 的两组记录。

此处的 16 行逻辑页只是控制损坏范围，实际缓存仍连续。连续后缀实验没有实现生产引擎的分页、跨页锚点抽样和数据传输流水。不同设备、线程、算子版本的数值与延迟可以改变。请优先检查同一路径的完整恢复和分组全长对照，再解释变体差异。
