# 跟踪一次生成

在 blog 根目录使用装有 PyTorch 的 Python 运行 `python3 examples/workloads/decoder/generate.py`。脚本按相对路径读取 [MiniDecoder](../../shared/models/mini_decoder.py)，无需下载权重。只下载脚本时也要按上述相对目录保存模型文件。

[参考记录](./results/trace.json)来自 PyTorch 2.7.1+cpu、FP64、单线程。模型按种子 17 初始化，用绝对位置嵌入。从已分词的请求开始，给定四个均匀分布抽样值，按词表顺序用概率累积分布取样。不同版本的初始化可能改变抽样结果。

每次都将实际输入的整个前缀从头计算一次，核对新增行的全部 logits 和所有层的 K、V，绝对与相对容差各为 1e-12。另查短前缀、单 token 请求和错用等长缓存。kv_bytes 统计键值元素所需的字节，不含底层共享存储中的其他内容、分配空隙和中间激活。

[前向计算](../../../docs/book/courses/workloads/decoder/forward.md) · [连续生成](../../../docs/book/courses/workloads/decoder/generation.md)
