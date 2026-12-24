# 地址、覆盖与异步交付

[AI 编译通用原理第 13–15 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/addresses.html) · [环境与版本](../../environments/README.md)

从下载包解压后的 `principles/` 或仓库根目录进入 `examples/compilation-principles/storage/`，再运行下面的命令。三组推演只用 Python 3.10 及以上的标准库。后面的真实系统对照可以分别选择，原始输出在 `results/`。

## 位置 21 有几个读者

```sh
python3 views.py
```

第一行中取出第 3 行第 1 列，第二行中取出第 2 行第 1 列，行列号都从 0 开始。试着先从起点和两个步长算出位置，再看方括号中的编号。将 `B[2,1]` 改成 99。为什么 `A` 中已经读到 99，原先按行抄下来的副本仍有 21？

[views.py](./views.py) 把描述符和读到的内容分开。`index` 只产生一个整数位置，`read` 才访问列表。这里用一个列表对象代表一份分配，限非负整数步长。`injective` 用最大公约数判断，`compact` 要求逐行取得的位置连续向前。把形状固定成三行四列，试着各给一组步长，使这两个判断同时成立、只成立一个、同时不成立。能否只满足连续性而不满足单射？

最后四行改变六列拼接的切分点，读取窗口保持为 `[1,4)`。从输出找出哪些请求根本不需要读右表，检查碰到右边界时，是否会越过左表去读空的一侧。参照 [views.txt](./results/views.txt)。

有 PyTorch 时可继续运行

```sh
python3 torch_views.py
```

[记录](./results/torch_views.txt)来自 PyTorch 2.7.1+cpu。`same storage` 比较这里同时存活的非空 CPU 张量的存储起始地址。`byte delta` 只在共享时比较两份视图的首元素指针。找出展平后仍保持步长 2 的视图，再看哪一次展平需要复制。末两行的 `packed assumption` 故意忽略了布局，地址仍在分配范围内。

## 改动一个读者、一个次序或一个位置

```sh
python3 reuse.py
```

1. 先写高位的版本把 5 改成 12 以后，还有哪一轮需要原来的 5？再从第二行需要的偏置倒查第一行的写入。这两个错误版本只在 Python 列表上顺序执行，供比较用。
2. 在 `peaks` 的两组输出里，区分调用完成后保留的容量与调用执行中还需要的工作区。能否构造三份工作区大小不同、按输出大小升序执行却达不到最小峰值的调用？
3. `first_fit` 输出每次动作后的放置区间、活跃容量与已经扩展到的范围。用纸笔给相同请求排另一组起点，和[记录](./results/reuse.txt)对照。分配以后不能移动，结束时间不同的对象也可能有一段共同存活的时间。

若有 MLIR 20.1.8 的 `mlir-opt`，接着检查 [destinations.mlir](./destinations.mlir)。先预测四个函数各自是否会产生新分配和复制，再看两份 IR。

```sh
mlir-opt destinations.mlir --one-shot-bufferize='bufferize-function-boundaries test-analysis-only print-conflicts'
mlir-opt destinations.mlir --one-shot-bufferize=bufferize-function-boundaries
```

第一条只做分析。在 [conflicts.mlir](./results/conflicts.mlir) 找到 `@observe` 中同组的定义、写和读。第二条真正做变换。对照 [buffers.mlir](./results/buffers.mlir)，把 `@early` 和 `@observe` 中分别读到旧数的语句圈出来，沿返回位置查明哪个函数允许覆盖输入。`@fill` 为什么也需要分配却不复制？这里检查的是实际生成的 IR，没有执行这些 MLIR 函数。即便工具版本相同，冲突编号也可能变化。把同一次运行中编号一致的 `DEF`、`READ` 和 `CONFL-WRITE` 对在一起。

## 通过 C 接口交付两张表

在 Linux 上安装 GCC 后运行

```sh
python3 host.py
```

[主机程序](./host.py)在临时目录里把 [entry.c](./entry.c) 与第 12 章的 [row.c](../schedules/row.c) 编入同一动态库。保留下载包中两个目录的相对位置。记录使用 Linux x86-64、GCC 11.4.0、C11、`-O2`，调用只用 Python 标准库。

第一次输入隔列取数。先核对两份结果的返回次序，再检查另一次调用和写入之后第一次的差值是否保持。错误参数测试给两个输出预填 123，形状、输入容量、极大行列步长或输出容量有误时，要求在写入前拒绝。最后使用四种行数、三种列数、两种输出约定、五种输入布局和三种偏置间距，对照逻辑行生成的 360 份预期结果。见 [host.txt](./results/host.txt)。

这里传递的数组各有自己的空间。不要用虚报容量或悬空指针试验 C 的边界检查。若要研究别名对结果的影响，可以回到 `reuse.py` 中用共享列表实现。第 15 章另用 TVM 0.20 的 `runtime.py`对照两个输出地址，TVM 教程工程由实验中心单独提供，不影响本组运行。

## 主机什么时候能取两张表

```sh
python3 orderings.py
python3 -m unittest -v test_storage
```

[orderings.py](./orderings.py)中 P 写分数，C 读分数生产差值，D、Y 分别回传分数与差值，R 用三个 9 覆盖分数区。每项任务在模型里整体执行，`DR` 要求 D 先于 R。打印每种次序后，第一份是主机差值，第二份是主机分数。

`orders` 要让每个排列都接受同一组依赖检查。即使传入 `iter(EDGES)`，也会先把边保存为元组，防止第一轮检查就耗尽迭代器。

在[记录](./results/orderings.txt)中找一对只把 D、R 调换的次序。去掉 `DR` 后，能否只看差值判断分数也已正确交付？最后三段则是另一项实验，五批数据轮用一到三个槽，表中三列区间依次表示上传、计算、回传。找出第 2 批上传最早开始的时刻和它的限制来源。时间单位全是模型约定。

[测试](./test_storage.py)包括小形状穷举、用真实拼接核对分段读取、邻项求和、四个调用的全排列、连续地址和各类顺序约束。通过有限用例仍需说明一般输入上为什么成立。

### 在 CUDA 上有意回传两个不同的版本

有 NVIDIA GPU 和 CUDA 工具链时可以另做这一项。以下是本次使用的编译参数，按实际设备与工具链修改目标架构。没有设备可以直接读 [events.cu](./events.cu) 和[实测输出](./results/events.txt)。

```sh
mkdir -p runs
nvcc -std=c++17 -arch=sm_89 -O2 events.cu -o runs/events
./runs/events
```

本次为 WSL、RTX 4060 Laptop GPU、驱动 566.26、nvcc 12.4.131。核对 `ready`、`used`、`copied` 分别保障了哪些读取。两种程序都按事件明确规定冲突访问的顺序。第一次回传原分数，第二次故意回传覆盖后的三个 9。程序按这两个预期检查。没有安排无同步的竞态实验，也没有测量传输与计算的重叠比例。

## 独立任务　两个只读窗口归还之后

<!-- #region windows -->

一批设备分数占连续的八格，原值是互不相同的 0 到 7。生产任务结束后，读者 A 按顺序复制 `t[0:8:2]` 到自己的主机数组，读者 B 复制 `t[2:6]` 到另一份主机数组。两位读者各发出一个完成信号，谁先结束都可以。你只知道整个任务是否完成，不知道任务内部已经读了哪几格。

下一批按位置写入 `100+i`，允许拆成几项独立任务。它可以在旧分数准备好后开始，但不能毁掉任何仍应交付的原值。不能另存旧分数。主机取完第一批两份结果后仍要能独立读取它们。

请自行设计写入的分组和等待关系。要求每一格在不再需要等待读者时就允许启动更新。列出 A 先结束、B 先结束时各自已经允许的写入，给出能暴露一次过早覆盖的具体次序，并说明自己的分组为何涵盖全部允许的次序。最后只改变一位读者的切片，让原来的分组需要修改。用纸笔或 Python 验证即可，无需在设备上制造冲突。

<!-- #endregion windows -->
