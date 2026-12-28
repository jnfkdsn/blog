# 领域方言与互操作

第 63–65 章可以分开做。第一项研究加法读哪个位置，第二项研究位置上的数怎样解释，第三项研究哪些位置可以省略。三个目录入口共用这个手册和构建驱动。先解压 MLIR 实验包，进入 `examples/mlir/domains`。源码、调用入口、记录和数值判据都在这里。

```sh
python3 check.py
```

只需 Python 3.10+ 标准库。命令读取已有记录，检查选定的 IR 结构，对照关键输出，并用分数重算十个码对。它不会调用 MLIR 或安装任何软件。

## 实调准备

实测 Linux x86-64。将 `LLVM` 设为 LLVM/MLIR 20.1.8 的构建或安装前缀，具备 X86 后端、标准方言和稀疏运行库。需要 `bin` 下的 `mlir-opt`、`mlir-translate`、`mlir-runner`、`llc`，`lib` 下的 `libmlir_c_runner_utils.so`，以及系统链接驱动 `cc`。使用同一份构建。这里的原版 `mlir-opt` 没有额外注册 StableHLO。

```sh
export LLVM=/path/to/llvm-20.1.8
export PATH="$LLVM/bin:$PATH"
python3 check.py --build
python3 check.py --build --compare
```

后两条任选一条。`--build` 重建三个案例在 LLVM 上的 19 份记录，额外文件和新记录只写入 `runs/`。记录 MLIR 文本时统一保留一个末尾换行。另加 `--compare` 会逐字对照 `results/`，适合相同版本的构建。遇到差异，先辨认差异来自数值、诊断还是打印格式，例如浮点 NaN 的符号。JAX 部分另行运行。若只想查某一步，可以直接用各节的小命令。

### 第 63 章　图表示的两条路径

```sh
mlir-opt broadcast.mlir --tosa-validate=profile=mi
mlir-opt broadcast.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
```

在 [Linalg 输出](results/broadcast-linalg.mlir)里比较 `pair`、`bias`、`outer` 和 `rows`。找到第二个输入映射中的 0。再到 `rows`，找一行输入怎样先变成两行，为什么最后的加法可以用恒等映射。把 [broadcast.mlir](broadcast.mlir) 中所有 `?x3` 换成 `4x3` 可单独观察静态形状错误。

[构建驱动](check.py)另将原文件和 [row-call.mlir](row-call.mlir) 一起编译。缓冲化后经循环、LLVM 方言、LLVM IR 和本机目标文件，链接成可调用共享库。`runs/rows.ll` 保留翻译结果。[宿主](native.py)只实调动态入口，在进入函数前拒绝不合条件的行数。[记录](results/graph.txt)还列出了另一个工具未能解释的操作。

**可选的 StableHLO 往返。** 可直接读[导出文本](results/matrix.mlir)、[通用文本](results/generic.mlir)、[读回文本](results/restored.mlir)、[结果](results/exchange.txt)和[错误轴诊断](results/axis-error.txt)。要重新生成，请另开独立 CPU 环境。实测 CPython 3.12.4，[依赖](requirements.txt)固定到 JAX 与 jaxlib 0.7.2。不要把另一套 MLIR Python 绑定带进该进程。

```sh
python3.12 -m venv runs/jax
env -u PYTHONPATH runs/jax/bin/python -m pip install -r requirements.txt
env -u PYTHONPATH runs/jax/bin/python exchange.py --compare
```

[exchange.py](exchange.py)把 `lower` 的结果送去 CPU 编译，再独立写出目标为 1.10.0 的可移植制品，在新上下文读回求值。输入均为有限的精确小整数，结果同 NumPy 参考值逐项核对。制品只在内存里传递，五份新记录写入 `runs/exchange/`。本次读写使用同一个库，未运行另一版本的部署工具。

回到没有注册 StableHLO 的 `mlir-opt`。下列命令只对通用文本做一次尝试。观察运行结束后广播是否还在。把属性里的 `array<i64: 1>` 改成 `array<i64: 0>` 再比较。主驱动直接用随书文本做了这两次对照，无需安装 JAX。

```sh
mlir-opt results/generic.mlir --allow-unregistered-dialect \
  --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
```

### 第 64 章　量化类型与整数实现

```sh
mlir-opt grid.mlir --strip-func-quant-types
mlir-opt grid.mlir --strip-func-quant-types --lower-quant-ops --canonicalize
mlir-opt outside.mlir --tosa-validate='strict-op-spec-alignment=true profile=bi'
mlir-opt integer.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
mlir-opt results/scale.mlir \
  --pass-pipeline='builtin.module(func.func(tosa-to-arith{include-apply-rescale}))'
```

[grid.mlir](grid.mlir) 用步长 1/4 做标量编解码，另有按列解码的结构观察。对比[去掉签名上的量化类型](results/stripped.mlir)与[展开操作](results/grid-arith.mlir)。实调标量入口，检查 256 个码的往返，再用格点之间的数观察截断。不要向这个浮点转整数入口传入截断后无法表示的值。

[outside.mlir](outside.mlir) 专门用来检验验证器的覆盖面。这一版检查器会放过有符号 32 位直接缩放到无符号 8 位的写法。该模式超出操作定义中的支持表，不能据此交付。

[integer.mlir](integer.mlir) 是独立写出的整数算法，选用表中的两步。第一步限到有符号八位范围，第二步用单位倍率把原点平移 128。输入步长 3/8，输出步长 1/4，零点均为 128。查看[标量缩放](results/scale.mlir)和[算术展开](results/integer-arith.mlir)，找出偏置、算术右移和限幅的相对次序。驱动让两个数组的 256 对元素分别相加，调用 256 次。每次用独立的有理数定义核对全部输出，保留[十对样本和汇总](results/codes.txt)。这覆盖每一种输入码对，参数和数组排布固定。

### 第 65 章　按层级生成循环

```sh
mlir-opt matvec.mlir --sparsification
mlir-opt matvec.mlir --sparse-reinterpret-map --sparsification
mlir-opt merge.mlir --sparse-reinterpret-map --sparsification
```

[matvec.mlir](matvec.mlir) 从稠密常量构造 CSR。第一条命令并未展开乘加。第二条的[内层循环](results/csr-loops.mlir)要分别用槽号取矩阵值和列号。想生成 CSC，只把第一行映射右侧换成 `(j : dense, i : compressed)`，保持逻辑输入与乘加不变。[调度后](results/columns.mlir)和[生成循环后](results/csc-loops.mlir)分别能看见轴的重解释与实际的累加位置。检查[空行初值](results/csr.txt)及[换序结果](results/csc.txt)。

[merge.mlir](merge.mlir) 使用两份有序、坐标唯一的压缩向量。[合并循环](results/merge-loops.mlir)中跟踪 `while` 交出的两个游标，观察哪一个 `for` 消费剩余项。[结果](results/merge.txt)单列位置、坐标和值。再到 [nested.mlir](nested.mlir) 给和式乘上第三个输入，跟踪[三个循环](results/nested-loops.mlir)中的 C 游标怎样传递，核对[最后一项](results/nested.txt)由哪个循环交出。可分别运行这三个输入。

```sh
for file in matvec.mlir merge.mlir nested.mlir; do
  for mode in true false; do
    mlir-opt "$file" --sparsifier="enable-runtime-library=$mode" |
      mlir-runner -e main -entry-point-result=void \
        -shared-libs="$LLVM/lib/libmlir_c_runner_utils.so"
  done
done
```

`--build` 还生成 `runs/csc.mlir`、`runs/sparse-inf.mlir` 与 `runs/dense-inf.mlir`。末两份只在同一个向量里放入一次正无穷大，比较[压缩执行](results/sparse-inf.txt)和[稠密执行](results/dense-inf.txt)。在 `runs/csr-true.mlir` 与 `runs/csr-false.mlir` 搜索 `newSparseTensor`，核对对象创建方式。两次都加载了打印辅助库。练习中的仪器协议需要另建实现，本目录只提供用来研究上述机制的输入。
