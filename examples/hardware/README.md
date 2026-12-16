# 两块数据何时能共用一个缓冲区

[GPU 流水](../../docs/notes/hardware/gpu/async_pipeline/slot_lifetime.md) · [NPU 事件](../../docs/notes/hardware/npu/ascend_mechanisms/events.md) · [矩阵计算](../../docs/notes/hardware/gpu/matrix.md)

下面三条命令均在 `examples/hardware` 目录运行。只用 Python 标准库。前两次实验研究同一件事，一份数据写完以后，最早什么时候能把下一份数据写到同一处？

```sh
python3 async_pipeline/slot_model.py
python3 npu/event_order.py
python3 tensor_core/mma_tile.py
```

**先看具体的一次读。** 第一个程序里，第 0 块占用 S0，从时刻 3 读到 7。第 2 块也要用 S0，所以它从 7 开始搬。把第 0 块最后要读的数提前换掉，输出 `y[3]` 就会从 16 变成 24。再看只改搬运、使用时间或缓冲数量时四块数据总共需要多少个时间单位。这些时间是模型参数。

**再换成所有允许的次序。** 第二个程序列出三块数据在三条流水上的可能完成顺序。四列依次是槽数、是否要求旧数据已存出、允许的顺序数、结果错误的顺序数。两个槽、没有释放约束时，42 种顺序里有 21 种出错。加上约束，剩下 21 种都正确。这里枚举的是一个小模型的合法次序，不能把 21/42 理解为某台设备出错的概率。

**回到矩阵的具体位置。** 第三个程序检查矩阵片段的归属、尾部填充与数值。切换 K 后，对照有效元素数与实际分块。目录内的 CUDA 探针和 PTX 输入另有架构与工具链要求，见各专题正文。上述 Python 命令不执行设备指令。
