---
title: MiniTensor · 多目标编译与异步交付
description: 用两个前端向同一后端送图，检查实际 CPU 入口、设备内核、上传与下载，再让两次请求共用权重并逆序完成下载。
outline: [2, 3]
---

# MiniTensor · 多目标编译与异步交付

[下载工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [上一阶段](./VERSIONS.md) · [独立实践](./practice/TARGETS.md) · [架构课](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/targets/boundaries)

选同一份程序，先把乘法留给 CPU，再让 GPU 接管乘法。最终结果要交还给主机。如果还要取走中间乘积，哪一份程序必须多做一次下载？

```python
@mt.function
def forward(x, w, b):
    c = x @ w
    return c, mt.relu(mt.bias_add(c, b))
```

这次从图的使用关系一路追到启动函数和完成事件。第五阶段的动态行数服务仍可独立使用。这里编译一张固定形状的图，给它增加另一套目标实现。两项请求可以共用常量，但没有把动态缓存和热更新接到设备上。

## 先确定可以发射哪些程序

完整解压，在含 `examples` 的目录运行。第一步只需 Python 3.10+ 标准库。

```sh
cd examples/compiler-architecture/minitensor
python3 test_targets.py
```

[第一份记录](./results/targets/static.txt)中，9 行的同一计算，返回 `Y` 时选 `cuda`，返回 `CY` 时选 `cpu`。8 行的另一项选 `split`，全设备候选旁边留了一条拒绝理由。这一步只做静态判断，假定三种实现都已安装。

[入口](./mt/__init__.py)沿用 `mt.compile`，先用 `mt.trace` 或 `mt.from_export` 得到源程序。默认 `target="cpu"` 仍调用原编译器并生成 `model.so`。其他目标暂用 `opt="off"`，由[多目标驱动](./targets/build.py)保存一份源文件，调用 `mt-opt verify` 与 `mt-opt graph`，核对前端图和返回列表。之后才查[候选](./targets/partition.py)。

| 目标 | 计算在哪里做 | 条件不满足时 |
|---|---|---|
| `cpu` | 原 CPU 编译链 | 保留该编译链的诊断 |
| `split` | CPU 点积，GPU 偏置与激活 | 拒绝，不能偷偷改到全 CPU |
| `cuda` | 两段都在 GPU | 同样拒绝 |
| `auto` | 按可用候选的估算选择 | 无法接管的合法图回到原 CPU 编译链。部署时无可用设备可在提交前改走 CPU |

### 识别区域和输出

对照[源图](./results/targets/source.mlir)与[解析结果](./results/targets/graph.json)。三个输入槽依次是 X、W、b。点积产生 3，偏置加法产生 4，激活产生 5。必须按此顺序有且仅有这三个操作。要求返回 5，允许同时返回 3、交换顺序或重复。若还要 4，后处理中的加法结果没有独立写出口，现有实现就无法兑现。

三个维度都是正整数。行内核族限定 `M ≤ 65535, N ≤ 256, K ≤ 4096`，全设备点积另限 `K ≤ 256`。这是本工程愿意发射的范围，不是硬件的最大问题尺寸。`K=257` 仍可让 CPU 算乘法。若前端图本身不合法，首先是程序错误，不能当作普通的后端未命中。

### 让位置选择对返回值敏感

[决策记录](./results/targets/decision.json)分开保存请求、选择、各条路径的工作和传输。固定目标会保留其他候选供比较。以 `2 × 3 × 5` 为例，`cuda` 的估分没有胜出，选择它是为了检验指定实现。

这里另设一套能随形状变化的教学模型。令 $a=MN$，$g=MNK$。主机点积、后处理分别计 $g,2a$。设备点积、后处理分别计 $24+g/16,24+a/4$。每次传 $B$ 字节计 $32+B/16$。选择器按一次冷请求相加，假定设备上还没有模型参数，忽略进程启动和模块装载。[后面的双请求实验](#共享一次上传会改变放置选择吗)再单独改变这个假定。

在 `9 × 3 × 5` 上，CPU 花 225。全设备两段计算合计 67.6875，上传与一次下载合计 151，总分 218.6875。再下载 180 字节的 C 需要加 43.25。于是自动选择转到 CPU。选择变化在[实调记录](./results/targets/device.txt)里对应不同的函数名。估分没有使用实测时间，不能用来推断这台 GPU 的加速比。

## 从同一个循环生成两种调用入口

先按[构建说明](./README.md#构建编译器并生成第一份制品)编译 `runs/build/mt-opt`，把 LLVM/MLIR 20.1.8 工具放进 PATH。需要 Linux x86-64、C++17 编译器。每次试验给一个新目录。

```sh
MT_DISABLE_CUDA=1 python3 test_targets.py --build runs/targets-host
```

这条命令让生成器只产生 CPU 目标。可以查[主机记录](./results/targets/cpu.txt)中原先的 `mt_run_v1` 和这次按两个区域生成的 `_mlir_ciface_dot`、`_mlir_ciface_post`。两者都实际执行。没有设备时仍能核对图匹配、CPU 代码和对不支持请求的处理，但不能据此确认 GPU 运行。

[生成器](./targets/lower.py)从已经核对的区域取出 M、K、N，构造相同结构的[乘法循环](./results/targets/dot/loops.mlir)与[后处理循环](./results/targets/post/loops.mlir)。行和列并行，收缩轴有序。每行选能容纳 N 列的二次幂线程数，至少 8。行尾保护包住全部读写。

CPU 版把循环降到 LLVM 对象。设备版做并行映射和内核抽取。对照[抽取的乘法](./results/targets/dot/outline.mlir)和[抽取的后处理](./results/targets/post/outline.mlir)，检查每个入口的参数次序与启动尺寸。工具链以静态裸指针约定生成 PTX。宿主编译时把内核文本嵌入程序，运行时不再需要 MLIR 工具。

[乘法 PTX](./results/targets/dot/kernel.ptx)里依次可见 `mul.rn.f32` 和 `add.rn.f32`。[后处理 PTX](./results/targets/post/kernel.ptx)另做一次加法和比较选择。生成时关闭乘加收缩，保留原始文本 `raw.ptx`，核对入口、参数数目与浮点指令，给未标舍入的普通加法和乘法补上明确的最近舍入。这里依赖固定版本的打印形式。若传入任意 PTX，这些局部核对不构成验证器。

## 在设备上实调三条路径

这里需要带 NVPTX 的 LLVM/MLIR 20.1.8、CUDA Toolkit 12.4 的头文件、驱动链接库、可见的计算能力至少 8.0 的 NVIDIA 设备和支持上述 PTX 的驱动。构建器查找 WSL 和 Linux 的驱动目录，也允许用工具包中的链接桩构建。运行时必须能加载真正的 `libcuda.so.1`。只查第一台可见设备。环境基线见[环境表](../../environments/README.md)。

```sh
export CUDA=/usr/local/cuda-12.4
python3 test_targets.py --build runs/targets-device --gpu
```

[测试驱动](./test_targets.py)调用公开入口。也可以在本目录单独跑下面这一组。`invoke` 额外返回本次宿主记录，直接调用 `fn(*data)` 则只取模型结果。

```python
import mt
from test_targets import layer, inputs

src = layer(2, 3, 5, "CY")
fn = mt.compile(src, output="runs/my-device", target="cuda")
data = inputs(2, 3, 5)
results, log = fn.invoke([data])
print(log, results[0])
```

### 用一项实调检验分区

在[设备记录](./results/targets/device.txt)里查找 `case 2 3 5`。每次请求初始都从主机取数。下表是单请求中成功提交的有效载荷总量与同时分配的设备数组字节数。

| 路径 | 上传 | 下载 | 传输字节 | 设备数组字节 |
|---|---|---|---:|---:|
| CPU | 无 | 无 | 0 | 0 |
| 混合，Y 或 CY | b、C | Y | 100 | 100 |
| 全设备，Y | W、b、X | Y | 144 | 184 |
| 全设备，CY | W、b、X | Y、C | 184 | 184 |

混合版先运行 `_mlir_ciface_dot`，只启动 `post_kernel`。它的主机 C 一直保留着。全设备版依次启动 `dot_kernel` 与 `post_kernel`，即使不下载 C，两个内核仍靠设备上的 C 交接。因此第三行的传输与分配不同。表中不含上下文、驱动保留、主机数组、固定页暂存与进程间复制。这里计量的是显式申请与复制的字节数，未读取显存或总线计数器。

[宿主包装](./targets/host.py)把实参按声明的形状转换成紧密排列的单精度数组。原生子进程按 W、b 和每次请求的 X 读入二进制数据。输出按请求次序和原图返回列表写出。`YCC` 可以只下载一次 C，主机复制到不同的返回槽，测试会改写其中一份再观察另一份。

### 两次请求故意逆序下载

[原生程序](./targets/runner.cpp)一次处理一项或两项请求。共享 W 和 b 以前，包装层逐字节检查相等。两次请求的 X 不同，工作区和返回区各自独立。全设备路径的 W 和 b 共 80 字节，只上传一次。故传输从两次单独调用的 $2\times184$ 减到 288 字节。

定位 `case 2 3 5 CY cuda` 下的 `route cuda requests=2`，沿四个动作看最后使用。

1. 上传公共输入，记录 `ready`。两条计算流分别上传自己的 X，再等公共事件。
2. 每条流按次序执行点积和后处理，记录自己的 `computed`。下载流只等自己的计算。
3. 先提交请求 1 的下载。等待其 `done` 并收集主机结果后，才提交请求 0 的下载。此时请求 0 的输出区必须保留，哪怕它的内核早已完成。
4. 两边都可见才释放整组资源，按 0、1 的顺序返回。`visible 1 holding=0` 表示 1 的主机内容可读，0 的资源仍被保留。日志记录的是提交和等待，不能据此断言内核同时执行。

再读 `case 2 3 5 CY split`。两份乘积都在主机计算，上传的公共数据只有 20 字节的 b。再加两次上传 C 和两次下载 Y，共 $20+2(40+40)=180$ 字节。

实现保守地持有整组分配。更早释放哪些区间，要从各自最后一次读取证明。对同一个 `Bundle` 的不同调用也没有共享常驻上下文，进程在每次调用后退出。

### 共享一次上传会改变放置选择吗

固定 $M=8,K=3,N=5$，只返回 $Y$。有两份不同的 $X$，共用同一份 $W,b$。可以分别调用两次 `invoke`，也可以把两项请求一起交给它。后者仍然做两次八行乘法，没有把输入拼成十六行。

先用 `python3 test_targets.py` 看[末尾三行](./results/targets/static.txt)。[程序中的 `pair_costs`](./test_targets.py)取出原选择器给出的每份上传清单，只扣除第二次可以省去的传输。表内仍是串行相加的模型代价。

| 路径 | 单次 | 分开提交 | 合并提交 |
|---|---:|---:|---:|
| CPU | **200** | **400** | 400 |
| 混合 | 271.25 | 542.5 | 509.25 |
| 全设备 | 214.5 | 429 | **360** |

全设备方案单次比 CPU 多花 14.5，两次共多 29。如果能省下一次 $W$ 和一次 $b$ 的上传，省下的代价是多少？$W$ 占 60 字节，$b$ 占 20 字节，它们分别提交，因而要算**两次**固定开销。

$$
(32+60/16)+(32+20/16)=69.
$$

69 足以抵消 29，余下 40。混合方案的乘法原本就在主机，只能省下偏置的 33.25。两次请求的乘积不同，两份 $C$ 仍要各传一次。

再看[设备记录](./results/targets/device.txt)的三组 `case 8 3 5 Y`。每组先单独运行两次，再把相同的两份输入放在一次调用里。注意两件事。

- `auto` 三次都实际调用 CPU。编译时选择器只为一次冷请求估价，运行时收到两项请求也不会重新分区。另两组显式指定 `split` 和 `cuda`，以便核对未被选中的实现。
- `cuda` 单次复制 336 字节，两次分开共 672 字节。合在一起时，日志中只有一条 `H2D W` 和一条 `H2D b`，两份输入和两份结果照常传输，共 $80+2(96+160)=592$ 字节。`split` 则从 680 降到 660 字节。三条路径都逐项对照了解释器。只改第二项的偏置，包装层就会拒绝成对调用。

[第 24 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/targets/traffic)按副本给传输计价。在这里，还得知道两项请求能否使用[同一份参数快照](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/versions/retire)，设备副本能否保留到[最后一次读取](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/targets/lifetime)。若第一项还要等第二项到达，就得像[第 21 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/versions/waiting)那样另算等待。实调验证了复制次数、字节数和结果。全设备方案比 CPU 少花的 40 个单位来自模型，不能当成测得的延迟收益。

### 将三类失败分开

`K=257` 会在静态查询时排除设备点积。关闭设备可见性试验用的是包装层参数 `disable_device=True`，强制目标会拒绝，自动目标在提交前退到原生 CPU。两者都与运行中止不同。

在 `9 3 5 Y auto` 中，另一次调用提交内核后由宿主主动抛出异常。此时已经上传 188 字节，还没有下载。程序先同步上下文，成功后再释放，返回失败而不重新跑 CPU。若同步也失败，进程退出，不把存储交给下一项工作。这里实际注入的是宿主错误，没有模拟成功的硬件恢复。

## 改变输入来源，保持图语义

```sh
python3 test_targets.py --build runs/targets-export --export
```

在上述设备环境中另装 PyTorch 2.7.1 CPU。框架只负责导出与 CPU 对照，设备代码由本工程生成。`mm` 的版本返回 `(Y,C)`，另一个模型使用 `nn.Linear`，导入时要处理权重方向。两条路径都在第二次调用前改变输入与偏置。[对照记录](./results/targets/export.txt)检查了框架、解释器、原 CPU 库和设备结果。这里使用能精确表示的小整数。

测试还在原生构图上加入了一个对乘加收缩敏感的点积、最小正次正规数和 NaN。取 $e=2^{-13}$，先累加 $-1$ 再加 $(1+e)(1-e)$。分别舍入得零，收缩则为 $-2^{-26}$。两者经过 ReLU 都可能为零，所以必须观察 C。`compare` 比较单精度位型，NaN 只比较类别。一组探针不能代替对所有尺寸和所有浮点输入的证明。

接下来可以[增加一项真正能执行的新候选](./practice/TARGETS.md)。保留当前三条路径作为对照，先说清新增实现允许接管什么。

也可以改变请求之间的关系，继续研究[跨调用驻留与在途更新](./RESIDENCY.md)，或进入[第七阶段的语言扩展](./EVOLUTION.md)。
