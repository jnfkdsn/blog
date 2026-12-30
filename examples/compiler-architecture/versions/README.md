---
title: 动态形状、请求时间线与版本发布
description: 手算一次装载后的覆盖与六份请求的等待，再检查参数切换、过期任务和真实 CPU 结果。
outline: [2, 3]
---

# 动态形状、请求时间线与版本发布

[下载架构课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [第 20 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/versions/symbols) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/versions/practice)

一份服务接受 2 至 8 行数据。我们将改变三个条件。先撤掉库，再改变请求到来的快慢，最后让一个编译任务跨过参数更新。前两份程序只需 Python 3.10+ 标准库，时间用设定的单位表示，先后关系可以重现。末尾另有 PyTorch CPU 实调。

## 从所有可接受输入里找一格反例

完整解压，在含 `examples` 的目录执行。

```sh
cd examples/compiler-architecture/versions
python3 study.py
python3 test_versions.py
```

[study.py](./study.py) 从 `X[M,3]` 和残差 `R[M,2]` 绑定同一行数。下面的两个例子可以分开试。第一个例子里输出要占多少字节？第二个例子里保持标记数组等长，改变标记会怎样影响输出行数？

```python
from study import bind, compact
print(bind((7,3),(7,2)))
print(compact([1,0,1,1,0,0,0]))
```

`compact` 返回每个位置之前的入选数及最终行数。把标记全改为零，输出数变了，标记数组的长度没有变。

接着看 `classify`。B 需要行数是 4 的倍数且首地址按 16 字节对齐，E 固定为八行，G 接受全部 28 类合法实参。`BEG` 表示依此顺序尝试三个入口。比较 `BEG`、`GBE` 和 `BE` 的 [28 格统计](./results/history.txt)。若要检查某次部署中什么请求被遗漏，直接在函数末尾观察 `groups["-"]` 的实参对，不能只数成功调用次数。

## 同一个版本预算，三种到达间隔

时间实验重新选择候选。这里的 E 固定为**五行**，生成耗时 10，执行耗时 2。R 处理 4 到 8 行，生成耗时 8，执行耗时 4。通用 G 已经存在，执行耗时 6。预算只允许新增一种。请求依次为 `5 5 5 7 4 5`，每次开始处理时选定入口。

```sh
python3 study.py --gap 4
python3 study.py --gap 0
python3 study.py --gap 6
python3 study.py --gap 4 --build 6
python3 study.py --gap 4 --build 7
```

`before` 是上线前发生的编译工作，已包括在 `compiler` 里。`blocked` 只算当前请求直接等编译的时间。`end` 是末次完成时刻，`sum(response)` 对每份请求分别计算完成减到达，再求和。程序没有为两次运行共用热缓存。

比较最后两条命令。第二个请求在时刻 6 开始处理。约定同一时刻先发布再选择，后台花 6 还是 7 会直接改变第二次调用。把 `failed` 与 `base` 放在一起看，版本序列相同，消耗的编译工作却不同。这些试算都没有测量真实硬件速度。

## 让旧任务在更新后完成

```sh
python3 registry.py
```

[registry.py](./registry.py) 把每次取得引用、更新、撤销或完成看成一个原子动作。固定一张图的同一个尺寸，只改变冻结策略。读[两份记录](./results/registry.txt)时先遮住末尾的构建次数。第一个任务尚未返回，第 8 代参数已经就绪。此时乙查到的是同一个在途任务，还是要另起一次编译？两种情况下乙这次实际用哪个入口？

`mixed` 故意用旧乘积和当前偏置构造错误结果。`held` 在版本摘表后仍沿取得的引用完成。[回归检查](./test_versions.py)还包括一次撤销后重新登记、旧任务才返回的情形。模型假定各步已经正确同步。要观察两个真实线程在一次乘法与加偏置之间交错，可另看 [MiniTensor 的原生调用](https://jnfkdsn.github.io/blog/book/labs/mt-versions)。

### 只改偏置，还能调用旧入口吗

最后两行 `bias only` 来自一次独立对照。先等旧专用入口发布，再把 $(w,b)$ 从 $(2,1)$ 更新为 $(2,6)$。对 $x=1$，新请求应该得到 8。比较正常查表（`normal`）与跳过查表、指定旧代码（`force old code`）的结果。

| 参数来源 | 正常查表 | 指定旧代码 |
|---|---|---|
| 请求快照 | 命中旧代码，传入新参数，得到 8 | 同样得到 8 |
| 冻结的常量 | 登记新编译，本次先用通用版，得到 8 | 仍加上 1，得到 3 |

对读 `Use.parameters` 和 `Registry.acquire`。前者决定乘法与加法从哪里取参数，后者决定新请求能拿到哪份代码。只检查正常请求的 8，看不出旧代码究竟还会读取什么。`bias_only` 单独构造最后一列的调用，正常服务不会把冻结的旧入口交给新请求。

## 检查真实的导出模块、存储与浮点计算

选用 [PyTorch 2.7.1 CPU 环境](../../environments/README.md)。也可以直接拿[原始输出](./results/torch.txt)对读[实调程序](./observe.py)。

```sh
python3 observe.py
```

- `export` 对每组形状分别调用源模型和导出模块，另列按服务约束作出的判断。注意 1、1 与 4、1 两行。
- `prepare` 先做转置和连续化，再改原数组。保留首地址和读到的值两项观察。
- `batching` 先复算两种舍入，随后在一条 CPU 线程上用同样的输入行调用 `torch.mm`。改变批量时记录每个矩阵中出现的所有结果值。换库、处理器或版本后分界可能改变，不能把某台机器上观测到的分界写成通用断言。

这几组实验刻意分开。模拟器不知道框架的分派策略，框架观测也没有测到模拟器里的 10 个编译单位。最后可以[独立安排一次无编译器环境的版本切换](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/versions/practice)。
