# 张量程序基础实验

各组可以独立运行。下列命令从 `blog/examples/ai-basics/` 执行。网站上的 `README.md.txt` 是这份说明的文本副本。下载时保留脚本的原文件名，第三章的两个文件要放在一起。`results/` 里的同名文本可直接阅读，运行脚本只打印到标准输出。

记录环境为 Linux x86-64、Python 3.12.4。保留 Python 断言，不加 `-O`。脚本各用一次新的 Python 进程。只有自己选择的那一组需要安装相应依赖。

## 只用 Python

```bash
python3 rows.py
python3 differences.py
```

- `rows.py` 对照整行、分块与过早写出，复算广播、两种步长及相邻两数相加的覆盖次序。取值 −2 到 2、长度 1 到 6 共 19,530 行。每行用 1、2、3、4、8 五种块宽，合计 97,650 次。提前写出的错误按行数统计。
- `differences.py` 用有理数对照原定义、倒序写回和携带一个旧值的顺序写回。对四个读数的 625 组输入各试四个分段位置。最后用 `struct` 复算正文中特定的一组单精度舍入，不能用这几行程序模拟任意硬件的浮点环境。

## MLIR 顺序循环

把来自同一份 LLVM 20.1.8 构建的 `mlir-opt` 和 `mlir-runner` 放入 `PATH`，后者需要支持本机目标的 JIT。用 `seed.mlir` 和 `run_seed.py` 运行。

```bash
mlir-opt --version
python3 run_seed.py
```

脚本把 `scf.for` 转为控制流，再转到 LLVM 方言。三个入口依次检查最后加偏置、以偏置开头和空循环，打印两层中间表示。直接阅读 `results/seed.txt` 时，沿 `^bb1` 的第二个参数看初值从哪条边传入。比较的是每步有指定舍入次序的循环。

## 两项延伸对照

```bash
gcc -std=c11 -pedantic-errors condition.c -o /tmp/row-condition
/tmp/row-condition
clang-14 -std=c11 -O0 -S -emit-llvm condition.c -o -
mlir-opt storage.mlir --one-shot-bufferize='bufferize-function-boundaries'
```

`condition.c` 核对 C11 的关系表达式、`true` 和布尔转换。Clang 14 在 `compare` 返回前把条件位扩宽成 `i32`。`storage.mlir` 让调用者同时拿到旧值和新值。对照 `results/storage.mlir`，两处都另外分配存储，单格更新有一次复制，完整填充则没有。这项检查只到 MLIR 转换，未测量真机复制带宽。

## PyTorch CPU

参考结果使用 `torch 2.7.1+cpu`（`e2d141dbde55c2a4370fac5165b0561b6af4798b`）。后两项还需要可用的 C++ 编译器和可写的临时目录，本次使用 GCC 11.4.0。已有对应环境时直接运行四个脚本即可。新环境可以在本目录之外创建。

```bash
python3 -m venv /tmp/row-torch
source /tmp/row-torch/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy
python coordinates.py
python row_shift_fx.py
python inductor_rows.py
python realize.py
deactivate
```

- `coordinates.py` 验证 64 组形状和广播下标，包含零长轴。另测方阵、偏置梯度、`view`、`reshape` 和视图的存储大小。
- `row_shift_fx.py` 用 FX 修改脚本自身创建的纯函数。普通未命名 CPU 张量，输入同为 `int16` 或同为 `float32`，不使用自定义分派和其他会改变算子行为的环境。两个整数输入在原程序与改写程序进入图之前都扩宽为 `int32`。`fast` 表示选中专门图。脚本检查形状、轴、输出和命名张量的反例，再让 `b` 取自 `x` 的第一列，核对逐行、转置、隔列切片和扩展视图这四类输入下的输出能否独立修改。`caller` 记录扩宽前的布局与共享关系，`FX after widening` 由模块的前置钩子记录真正进图的输入。末尾的 CSE 对照手工比较分别计算、直接共享与独立复制。脚本只改写上面的几种图。
- `inductor_rows.py` 只返回 `Y`，再分别附上列视图、列副本和完整 `T`，最后换输入步长。对比逐项数值、步长、逻辑字节数和底层存储大小，打印生成的 `call` 和 C++ 主体。
- `realize.py` 用同一函数和输入，仅在编译期间临时记录 `should_realize_on_reuse`，按 4、2、1 比较读阈值。观察 `['add', 'load']` 一行和函数参数的变化。它与前一项都用临时缓存、单编译线程和单计算线程，不改安装目录。

后两项用了特定版本内部接口。CPU 指令集、编译配置或 PyTorch 版本不同时，向量宽度、分组、缓冲区和包装代码的格式可能变化。如果提取不到正文所示的片段，先查看 `run_and_get_code` 返回的完整字符串，核对版本及实际循环。生成的 C++ 还会经过下游编译。这里没有测量耗时或外存流量。

## JAX 的两个逻辑 CPU 设备

```bash
python3 -m venv /tmp/row-jax
source /tmp/row-jax/bin/activate
python -m pip install jax==0.7.2 jaxlib==0.7.2 numpy==2.5.5 scipy==1.18.1 \
    ml_dtypes==0.7.0 opt_einsum==3.4.0 flatbuffers==25.9.23
python shards.py
deactivate
```

脚本在导入 JAX 之前设置 `JAX_PLATFORMS=cpu` 和 `JAX_NUM_CPU_DEVICES=2`。前四组只改输入怎样分、输出是否每台设备留一份。第五组 `columns, replicated T and output` 用 `with_sharding_constraint` 让中间结果 `T` 也在每台设备完整保留。与第四组对照，注意 `all-gather` 的输入是刚做完加法的矩阵，还是已经减过最大值的结果。对照每个局部结果、全局值和分片说明，在 `results/shards.txt` 中依次查 `StableHLO`、`ENTRY` 与 `collectives`。为方便对照，优化后 HLO 省略了源代码路径等行尾元数据。脚本还核对该版本生成的几类集合操作。编译器也可能采用另一种正确的通信计划，换版本后应分别看数值、分片和生成代码。

这些是单机功能实验，输入放置和主机取回不在编译函数内。不能把集合操作的个数当成真实跨卡的网络传输次数。
