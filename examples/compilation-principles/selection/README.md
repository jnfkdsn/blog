# 稳定筛选与动态输出的交付

[AI 编译通用原理第 19 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/stable-selection.html) · [环境与版本](../../environments/README.md) · [结课实践](#结课实践)

从仓库或解压后的 `principles` 目录进入 `examples/compilation-principles/selection`。前两项和结课实践只用 Python 3.10 及以上的标准库。

## 从标记追到一次读取

```sh
python3 compact.py
python3 recheck.py
python3 -m unittest test_selection
```

[第一份程序](./compact.py)用同一个扫描函数处理一块的标记和块总数。看[结果](./results/compact.txt)里下标 6 的局部前缀、块起点、目的位置。`exact` 故意从最后一块向前写。`Scratch` 给出的 `View` 只能用到下一次成功筛选之前。第一次读取的列表由调用者另行收集。尝试把第二批全部标记改成零，再读两个视图。

[第二份程序](./recheck.py)用相同长度的不同掩码改变来源。再用两个反例区分填零、乘零和跳过。[运行记录](./results/recheck.txt)保留每次舍入后的求和结果。单测检查长度 0 到 8 的全部 511 种掩码、不同块长、空结果、重复值和旧视图，还包含对结课调用者的错误输入检查。

## 可选对照　只交出总分

```sh
python3 sum_graph.py
```

[两张图](./results/sum_graph.txt)来自 PyTorch 2.7.1+cpu。沿最后一次求和找到它直接使用的值，再查这份值的形状。程序单独导出[两段源码](./sum_graph.py)，在同一组七个整数上枚举布尔掩码。没有编译或测量两张图的后端实现。

## 可选对照　在 GPU 上读取有效区间

```sh
mkdir -p runs
nvcc -std=c++17 -arch=sm_89 -O2 device.cu -o runs/device
./runs/device
```

[设备程序](./device.cu)本次用 CUDA 12.4 和 NVIDIA GeForce RTX 4060 Laptop GPU。换目标时按工具链和设备调整架构参数。没有 GPU 可以直接对照[输出记录](./results/device.txt)。

两级扫描可处理的输入上限是块长的平方。七项示例使用四线程块。其余用 128 线程块，长度覆盖 0、1、127、128、129、300、16383 和 16384，各试全不选、全选、每三项留一项和只留末项。每种都跑精确分配与预留两条路径。先找 `host_m` 第一次有值的位置，再检查生产流和消费流用哪个事件交接。末尾的核对会读取所有有效的记录，计数和摘要相同仍不足以通过。不在设备上执行故意少同步的版本。

## 结课实践

读[完整题意](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/delivery-project.html)。这是一个独立的多批输出区，前面的单批实现没有提供答案。使用自己的一份副本。可以保留空白的 [submission.py](./submission.py)，将它复制为 `mine.py`，实现其中的 `Session`。

```sh
python3 caller.py --preview
python3 caller.py --module mine
```

如果直接在副本的 `submission.py` 里实现，可省略 `--module mine`。未填入口运行第二条会抛出 `NotImplementedError`。第一条只打印容量为 3 的示例请求。

### 接口

从 [interface.py](./interface.py) 导入 `Ticket` 和 `Short`。一次会话是串行的。容量固定，批号是整数，输入是整数列表和等长的 0/1 整数列表。不同批有不同批号，失败的批次可以用相同数据重试。

<!-- #region queries -->

- `Session(slots)`

  接收由调用者新建的列表，初始有 C 个 `None`。保留这一个列表，不能替换或调整容量。

- `select(batch, x, mask)`

  两份输入只读，返回后会被改写。开始时至多一份旧结果未释放。若剩余容量 F 足以放入 m 项，必须返回 `Ticket(m, handle)`，包括 m 为零。否则只返回 `Short(m)`，任何已有结果和空闲数都不能改变。

- `locate(handle, i)`

  只读查询。调用者保证下标 i 从 0 到 m−1，空结果不会触发查询。返回第 i 条记录所在的物理槽号。调用者会当场读取该槽，核对整数元组中的三项，依次是批号、原下标和原值。不同的有效记录各占一格。

- `release(handle)`

  释放一份活跃结果，之后不再使用该凭据。调用者可以先释放较新的结果。空结果也会释放。

- `free()`

  只读查询，返回 C 减去所有未释放结果的长度之和。

<!-- #endregion queries -->

凭据的表示由你决定，调用者只保留并原样传回。活跃结果可以分段。空闲格无须清零。除了 `slots`，只能长期保留管理位置所需的元数据。另行说明计算时的临时空间。不要把 [caller.py](./caller.py) 中的核对数据用于实现。

每次 `select` 或 `release` 可以重新安排物理位置。调用者在更新结束后记下各槽指向的对象，每次 `locate` 或 `free` 返回就立刻核对。查询期间不能补写尚未交付的记录，也不能清空或调换槽位。这份快照属于验收程序，额外检查的开销不计入你的算法。它只能检查查询前后的槽位，无法发现中间曾改写又恢复的内容，也看不到私有元数据的变化。

### 留一批请求检验设计

第二条命令先执行示例，再用种子 17 在七种容量上各发 30 批。调用者会在返回后立即改写两份输入，并在新请求与释放前后多次读取所有活跃记录。若失败，检查报错给出的批号、逻辑位置和实际内容。自行构造至少一段会考验自己设计的请求次序。

<!-- #region heldout -->

冻结方案和预测后，再另选先前未使用的整数种子，例如

```sh
python3 caller.py --module mine --seed 631
```

这时各容量改为 160 批，另含失败后的重试机会。请求由公开生成器给出。留出与否取决于你是否在确定方案之前已经看过或用过这些请求。程序只能抽查可见行为，不能证明不藏副本、峰值空间或任意历史的正确性。请另外给出手算的请求轨迹、不变量与成本记录。

<!-- #endregion heldout -->
