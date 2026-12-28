# 张量值与结构化算子　MLIR 第 35–37 章

解压 MLIR 实验包，进入 `examples/mlir/tensor-compiler/structured`。用 Python 3.10 或更新版本运行 `python3 check.py`，标准库就够了。它按源定义重算第 1 行第 0 列，和归档中的三行核对。这里没有调用编译器。先比较 `K=1` 和 `K=0`，再读 `K=2`。

## 生成 IR 和本机结果

本机复验使用 Linux x86-64、C++17、CMake、Ninja、`cc`、LLVM/MLIR 20.1.8。使用同一构建目录中的开发库、`lib/cmake/mlir`、`bin/mlir-tblgen`、`mlir-opt`、`mlir-translate`、`llc`、`lib/libmlir_c_runner_utils.so` 及本机目标。链接器需支持 `-z defs` 和 `-Bsymbolic-functions`。所用 MLIR 工具须带 Transform 方言的 Tensor、Linalg 扩展。重新导出 PyTorch 图才需要额外环境。

```sh
export LLVM=/absolute/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
runs/tensor-opt inputs/contract.mlir --split-bias
```

`--build` 在 `runs/` 中生成驱动、观测、循环、LLVM IR 和共享库。`--compare` 另将 `runs/observed/` 与 `results/` 中由这条命令产生的记录对读。归档的 MLIR 文本统一去除行末空白。`export.txt` 单独用下文的 PyTorch 环境生成。默认不覆盖归档。不要用 `python -O`，脚本使用断言检查结果。只在可信的课程源码上运行编译与装载。

末条命令的输出是 **[structured.mlir](results/structured.mlir)**。它保留两个张量函数，四个输入依次为 A、B、初值 D 和列偏置。`@both` 返回偏置前的 C 和加完偏置的 Z，`@last` 只给出 Z。后续研究缓冲化与调度都从这份程序出发。下面的切片、导入、卷积和故障对照各有独立输入。

## 第 35 章　按坐标核对写入

```sh
mlir-opt inputs/values.mlir --transform-preload-library=transform-library-paths=inputs/concat.mlir --transform-interpreter
mlir-opt inputs/two-dynamic.mlir --verify-each
sed -n '/^func.func @restore/,$p' inputs/values.mlir | \
  mlir-opt '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map'
```

第一条在 [values.mlir](inputs/values.mlir) 里把 `@join` 的拼接[分解为两次插入](results/values.mlir)。顺便看同一份结果的末尾，`@restore` 里的合并与展开也被折叠了。[三个观察函数](inputs/observe.mlir)在这条路径上分别读出新旧元素与行数、拼接后跨列复制的全部结果，以及折叠后返回的 18 项。对照 [elements.txt](results/elements.txt)。

第二条只检查[动态因子都由源张量提供](results/restore.mlir)的程序。该版本的缓冲化实现构造 `memref.expand_shape` 时会重新推断同组的两个动态长度，开启断言的构建可在此失败。

第三条单独取出原始 `@restore`，其中一轴固定为 3。跳过第一条的折叠，直接缓冲化，在 [direct.mlir](results/direct.mlir) 查 `arith.divsi` 的被除数来自哪个轴，商又用在哪里。这份 IR 用来读尺寸推断，没有替代第一条路径进入 CPU。

### 只剩一个动态长度，能否从乘积把它找回来

用[两份零宽输入](inputs/empty-rows.mlir)分别做三次转换。先看 `@four_to_seven` 返回的常数，再看 `@rows` 的返回值来自输入还是请求的行数。三条命令各自读入原始文件。

```sh
mlir-opt inputs/empty-rows.mlir --resolve-ranked-shaped-type-result-dims
mlir-opt inputs/empty-rows.mlir --canonicalize
mlir-opt inputs/empty-rows.mlir --transform-preload-library=transform-library-paths=inputs/concat.mlir --transform-interpreter
```

| 观察 | 固定 4 行，要求 7 行 | 两者均由调用者提供 |
|---|---|---|
| [查询展开形状](results/rows-resolved.mlir) | 7 | `%arg1` |
| [规范化](results/rows-canonical.mlir) | 7 | `%arg0` 的第 0 轴 |
| [应用模式](results/rows-folded.mlir) | 4 | `%arg0` 的第 0 轴 |

把末条命令的 `inputs/concat.mlir` 换成构建后生成的 `runs/empty-patterns.mlir`，去掉拼接分解模式，结果相同。这里保存 20.1.8 的 IR 差异。按 `output_shape` 的要求，两份函数应分别保留 7 和 `%arg1`。换版本时先核对这件事，不能把记录里的 4 当成正确答案。

**进一步缩小差异。** 只在第一个函数里把目标行数 7 改成 0。现在有两条独立的常量指令，分别给 `dim` 提供轴号、给 `expand_shape` 提供行数。先单独做一次公共子表达式消除（CSE），看看这两个用途能否共用一个值。再交换两个 Pass 的顺序。

```sh
sed 's/constant 7/constant 0/' inputs/empty-rows.mlir > runs/zero-request.mlir
mlir-opt runs/zero-request.mlir --cse
mlir-opt runs/zero-request.mlir --cse --canonicalize
mlir-opt runs/zero-request.mlir --canonicalize --cse
```

只读第一个函数。单独做 CSE 后，两个用途都读同一个零。后两条命令在本次构建上分别得到 0 和 4。开启 LLVM 断言的构建还可以加 `--mlir-disable-threading --debug-only=greedy-rewriter` 追踪规范化。先做 CSE 的轨迹中，`ConvertToStaticExpandShape` 把目标行数写入类型。另一条轨迹先折叠了 `tensor.expand_shape`，留下对原张量的查询。常量是否共享本不该改变指定的行数。这个实验用来定位处理次序的影响，不能据此把提前做 CSE 当成通用修复。

## 第 36 章　从操作本身取证

```sh
runs/tensor-opt inputs/maps.mlir --inspect-structured -o /dev/null
mlir-opt inputs/maps.mlir --linalg-generalize-named-ops > runs/general.mlir
mlir-opt runs/general.mlir --linalg-specialize-generic-ops
runs/tensor-opt inputs/products.mlir --inspect-structured -o /dev/null
mlir-opt inputs/products.mlir --linalg-specialize-generic-ops
mlir-opt inputs/conv.mlir --transform-preload-library=transform-library-paths=inputs/tile-conv.mlir --transform-interpreter --canonicalize --cse
```

- [映射记录](results/maps.txt)中 `iterators` 按循环轴顺序打印声明，`used` 查标量区域是否使用对应块参数，`bounds` 为接口给出的静态长度。将 `@stamp` 的目标宽改成动态再改成 4，可见[两种结果](results/width.txt)。`mlir-opt inputs/missing-axis.mlir` 预期失败。
- [通用表示](results/generic.mlir)中的整数乘法若换成加法，比较[原版](results/special.mlir)和[修改版](results/changed.mlir)最后的 `@dot`。修改版仍有相同的坐标，看看[接口识别](results/changed.txt)变了哪一项。
- 只把 `@stamp` 的目标和返回值都改成 `tensor<2x0xi32>`，保留三元素输入。核对[零宽反例](results/zero-width.txt)中推导的循环上界和目标宽度。两者矛盾，实验只打印分析和循环 IR，不能执行这段程序。
- [四种输入排列](inputs/products.mlir)都用两行、三列、每格四次乘加。逐个对读[收缩识别](results/products.txt)与[专门化](results/products.mlir)，找到识别成功却没有恢复名字的那一份。
- 卷积可以先从 [conv.txt](results/conv.txt) 推导循环界限，再看[分块结果](results/tiled-conv.mlir)中宽度为 4 的最后一个块怎样决定输入范围。没有在本实验里执行卷积或测量速度。

### 串行循环没有发现的错误声明

`--build` 从 `maps.mlir` 单独取出 `@sum`，在 `runs/misdeclared.mlir` 中只改第一个迭代器。检查[两份声明](results/iterators.txt)，再比较下面两次降级。把 `loops` 换成 `parallel-loops`，重看最外层。

```sh
for src in runs/sum.mlir runs/misdeclared.mlir; do
  mlir-opt "$src" '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-loops
done
```

两份[串行循环](results/sum-serial.mlir)相同。并行版分别得到[行间串行](results/sum-parallel.mlir)和[两轴并行](results/sum-misdeclared.mlir)。追到 `memref.store`，比较 `%arg2` 不同、`%arg3` 相同的两次迭代。后者有数据竞争，只查 IR，不执行。

### 步长为 2 的卷积

`runs/stride.mlir` 把输入宽度从 990 改为 1977，步长从 1 改为 2，其余条件不动。代替上面的 `inputs/conv.mlir` 运行同一条分块命令。看[最内层](results/tiled-stride.mlir)的 `%4` 与 `%6`，在输出起点 984、核偏移 2 时，检查切片的起点、长度和实际读取的坐标。

### 可选的 PyTorch 导出

用含 PyTorch 2.7.1+cpu 的 Python 执行 `python3 import_mm.py --compare`。它只处理一类四节点的 `torch.export` 图，将实际生成的静态 MLIR 与 [mm.mlir](inputs/mm.mlir) 比对。另存的[导出记录](results/export.txt)包含图和那次调用的完整输出。没有安装 torch-mlir 的要求。`check.py --build` 从 `mm.mlir` 出发，分别对原始、[通用](results/mm-generic.mlir)和[恢复命名](results/mm-again.mlir)的版本接入 [mm-at.mlir](inputs/mm-at.mlir)，[逐格调用](results/mm.txt)。

## 第 37 章　返回约定、输入检查与偏置位置

[Lesson.td](Lesson.td) 声明两个结果，[tensor-opt.cpp](tensor-opt.cpp) 共用 M、K、N 三组约束完成静态验证和动态检查。`runs/tensor-opt inputs/bad-width.mlir` 预期在验证时被拒绝。对 [contract.mlir](inputs/contract.mlir) 可将 `--split-bias` 与 `--inspect-structured` 连用，分别在标准输出和标准错误查看[计算](results/structured.mlir)与[索引关系](results/structured.txt)。

[check.py](check.py) 另接 [caller.mlir](inputs/caller.mlir)，让外部提供互不重叠的紧凑输入和输出。看 `runs/main-loops.mlir` 的 `@both`，确认四条形状断言出现在复制和元素访问之前。把 `@both` 的 `bufferization.writable = false` 属性连同花括号移除再比较，记得沿 `@read_both` 一直追到谁先复制了初值。改变源码时可以先去掉 `--compare`，其他行为检查仍然运行。

也可以从[四个函数的摘录](results/delivery.txt)开始。先比较两个内部函数中 `memref.store` 的目标，再数各自外层调用者有几条 `memref.copy`。摘录只保留相关指令，不能作为独立模块运行。

[调用脚本](native.py)按坐标独立计算整数结果，核对输入、输出和两端保护值。对行数、收缩长度、初值列数、偏置长度不相容的输入，脚本为两种入口分别启动子进程。当前 `cf.assert` 降低为打印消息并终止，测试要求[八次都按预期失败](results/rejections.txt)，不会让负例终止主脚本。

[偏置位置对照](inputs/placement.mlir) 只接收相容输入。`before` 在初值中加偏置，`inside` 故意在每次归约中都加一次。检查脚本复用双输出调用者的参数布局，单独调用 `@orders`，验证[错误候选究竟计算了什么](results/calls.txt)。本实验没有评测性能或一般步长。

最后可在个人副本中完成长度一广播的独立实践，保留一个只接受同宽偏置的原版。这里提供原版的执行环境和测试方法，新的期望、实现和鉴别用例由读者独立给出。
