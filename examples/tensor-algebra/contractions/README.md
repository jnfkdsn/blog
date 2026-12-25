# 从指标到执行

在本目录用 Python 3.10 以上版本的标准库即可运行指标、矩阵链和稀疏计数实验。PyTorch CPU 与 MLIR 各自可选，互不依赖。所有命令均在解压后的 `examples/tensor-algebra/contractions` 中执行。先写预测，再打开记录。

## 1　把一行指标写成循环

```sh
python3 labels.py
python3 terms.py
python3 orders.py
python3 -m unittest test_contractions
```

[labels.py](labels.py) 给每个不同字母一次取值机会。`table(shape, values)` 接收完整的按行数据，标量只有键 `()`。`strict` 只收这里构造的表和不带空格的显式公式，按第 14 章的严格轴长约定。`table((2,0), [])` 的三项[输出](results/labels.txt)中，先看键集合，再看数。若把结果表改成只在循环体内创建，哪两项会丢失？

[terms.py](terms.py) 单独写出三层循环，再和通用解释及两种先加权的次序核对。用 [terms.txt](results/terms.txt) 追踪 `(0,1,2)` 与 `(1,0,1)` 各自读到的旧值。这里要求输入是完整的矩形列表，另给输出列数，以便空的中间轴也能确定输出形状。末两行输入在过早归约后无法区分。

[orders.py](orders.py) 的接口接收合法标签和要合并的因子编号。将第 16 章的四个因子写在四张纸上，消去一个指标就换掉所有含它的因子。按 `jkl` 和 `jlk` 各走一次，和[每步标签](results/orders.txt)对读。集合不表示物理轴次序。若额外交出最左边两表的乘积，原本能共用哪步？

## 从代价表恢复矩阵链，比较稀疏计划

```sh
python3 chain.py
python3 estimate.py
```

[chain.py](chain.py) 以长度为 `n+1` 的非负整数序列表示 `n` 张矩阵。先用 `plan` 计算代价与切口，`recover` 给出嵌套的二元组，叶子是从 1 开始的矩阵编号。对照[五种计算树](results/chain.txt)，再把四张矩阵改成同样大小的方阵。并列最优时程序如何取舍？核对小规模结果可以用 `trees` 和 `evaluate`，它们不读取动态规划表。穷举只用于很短的链。

[estimate.py](estimate.py) 只存正整数项，缺省值为零，每个坐标至多一项。先找出参与两次乘法的下标对，分别预测**执行的乘法数**和**生成的不同坐标数**，再看[两行交换的记录](results/estimate.txt)。想改变规模可以换掉 `example(4, swap)` 中的 4，换成更大的正整数。按本实验约定，大于零的值相加不会消失。第 18 章会重新审查这个约定。

## 2　用 PyTorch 核对广播和观察

使用 PyTorch 2.7.1 CPU 环境运行 `python3 library.py`。看[记录](results/library.txt)里省去箭头和保留空箭头的区别，检查同一批值换成非连续视图的结果。若 PyTorch 本身支持广播，为什么单份输入的对角线仍会报错？

后半段使用很小的整数。先比较 CPU 整数收缩和 `terms.py`。再用双精度求一个线性观察对三份输入的梯度，分别和直接算出的系数逐格比较。换掉 `z` 再运行，三行 `pair` 应与 `linear` 而非 `full` 对读。尝试让初值的贡献恰好不可见，再解释这次读数能否单独检验初值。

## 3　对读手写 MLIR 与生成循环

使用 Linux 上 LLVM/MLIR 20.1.8 的安装前缀，其中 `bin` 里有 `mlir-opt`、`mlir-runner`，`lib` 里有 `libmlir_c_runner_utils.so`。按本机路径替换前缀。

```sh
python3 lower.py /path/to/mlir-install
```

脚本另建临时目录，打印目录名，检查四个输出与 [expected.txt](results/expected.txt) 是否一致。输入来自手写 [contraction.mlir](contraction.mlir)。复查 [loops.mlir](results/loops.mlir) 时先找填充，再找乘积循环里读取旧值的两条下标。最后看 [LLVM 方言](results/llvm.mlir)和[运行记录](results/runner.txt)。存档的 IR 仅去除了行尾空白和末尾空行。数值相同并不表明 PyTorch 生成了这里的循环。

若只读这一节，可以在纸面把 `fill` 的 10 换成 0，沿着两次更新解释哪些中间读数会变。自行修改程序时保留原记录用于比较。改初值后的输出与原先预期不同，脚本将报告差异。
