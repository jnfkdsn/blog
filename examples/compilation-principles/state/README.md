# 跨调用状态与激活重算

[AI 编译通用原理第 18 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/weights.html) · [版本与环境](../../environments/README.md)

从仓库或解压后的 `principles` 目录进入 `examples/compilation-principles/state`。同一下载包里保留相邻的 `graphs`、`schedules`、`transform` 和 `tensors` 目录。前三项只用 Python 3.10 及以上的标准库。

## 保留第一次评分，再换一个权重

```sh
python3 weights.py
```

[程序](./weights.py)直接调用第一章的 `build`。关注[记录](./results/weights.txt)中旧表和本次使用旧副本算出的表。它们都含 7.5，只有一个位置应该出现这个值。再看 `Weights` 对输入取得什么副本、从哪个入口接收更新。把一次赋值换成对同一项先改后改回，观察重建次数。

## 改变计算次序

```sh
python3 step.py
python3 schedule.py
python3 -m unittest test_state
```

[连续两步](./results/step.txt)用有理数。先遮住 `dx`，找出只检查两次预测无法发现的错误。测试里用两个方向各做一次扰动，平方项正好相消，可以独立核对两个梯度。

[调度器](./schedule.py)里每个二元组是本阶段开始时的保留项和依次执行的节点。对照[各步的存活集合](./results/schedule.txt)，只改 `REDO` 最后一行，试试 `("d","e")` 和 `("ad","e")` 各在哪里报错。这里固定拓扑次序，每步申请独立输出后再回收不用的输入。只模拟已给出的调度，不搜索其他图的最优解。

## 用框架追踪真实的状态

以下记录来自 PyTorch 2.7.1+cpu。先导出带缓冲区的模型，再在 eager 模式下检查矩阵反向和随机重算。

```sh
python3 buffer.py
python3 old_weight.py
python3 unused_gradient.py
python3 replay.py
```

- [权重更新](./old_weight.py)分别让第二次求导读取原权重、遇到被改写的张量、读取前向使用的副本。[记录](./results/old_weight.txt)中的 `manual` 行是额外手算的错例，`early` 才是实际求导时的反应。
- [平移改写](./unused_gradient.py)直接使用第 8 章的 `single`。先看[前三次更新](./results/unused_gradient.txt)，只改变候选运行前 `c.grad` 的初值，检查权重衰减是否生效。后面的穷举另走一次正式入口，核对任一实参需要梯度时都会选回原函数。这里比较的是同一版 eager SGD 的单步行为。
- [随机重算](./replay.py)记录前向与反向实际见到的掩码。把[结果](./results/replay.txt)中的首个不同位置对回原掩码。只对照种子相同、插入取数次数也相同的运行。不同构建的随机序列可能不同。
- [导出图](./results/buffer.txt)给出显式的状态输入和两个输出。用相同的增量序列，比较自己传状态与调用导出模块的结果。最后一次写入 99 只修改用户结果。图签名和打印名取决于版本。

另有一次可选的 Linux CPU 编译。需要上面的版本和可用的 C++ 编译器。这个脚本用了 Inductor 内部的源码记录入口。

```sh
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1 python3 inductor.py
```

[实测记录](./results/inductor.txt)列出两次调用完成后仍可读取的分数和差值。先从 `schedules/matrix.py` 的 `example` 求出第一格应当改变多少，再对照[这次编译](./inductor.py)截取的调用。不要把编译回调次数当作执行次数。
