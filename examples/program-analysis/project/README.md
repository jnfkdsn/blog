# 实现一项分析并研究它

下载完整的程序分析实验包，解压后进入 `examples/program-analysis/project`。主实验使用 Python 3.9 或更新版本的标准库。记录来自 Linux x86-64、CPython 3.12.4。这里复用同包 `calls` 的输入、效果分析和教学编译器接口，`precision` 的规则及 `abstract` 的已知位实现。请保留包内目录关系，正常启用 Python 断言。

```sh
python3 joins.py
python3 groups.py
python3 optimize.py
python3 replay.py
python3 study.py
python3 -m unittest -v test_project
```

前五项可对照 `results` 下的同名文本。若只想先确认优化改变了什么，从 `python3 replay.py` 开始。记录中 `overlap` 负对照的 `bias 1` 和 `bias 2` 各把原版、新版与刻意保留的错误版排在一起。

## 第 34 章　两条路径能共同保证什么

`joins.py` 的 `concrete` 在八位字上沿模加后继枚举到闭包。`sparse` 只重访使用者，`None` 表示没有值到达。`step None` 不带回边。`step 1` 与 `step 2` 允许任意有限轮。输出的跟踪只记录值的变化。先预测第二次出现 `bit` 会在哪一组，再看跟踪。

`groups.py` 检查完整的连续组。组首偏移以元素计。`inspect` 的每个五元组给出组首、相对一个对齐原点的字节地址、是否对齐、是否全在行内和掩码是否全开。输入是普通的一行，调用方提供有效行、足够的底层存储、合法的二次幂分组和不会回绕的地址算术。掩码从左到右对应递增的元素下标，接受 `"1101"` 这样的二进制串或布尔值、0/1 整数序列。它不会向设备发起读取。

## 第 35 章　编译并执行带重叠写入的循环

`scan.toy` 是固定输入，函数里的 `dst[0] = v` 是唯一的源码编辑位置。`source.compile_input(j)` 可以将字面量换为 0、1 或 2，再走教学编译器的模块解析、SSA 构造和验证。`source.summary` 用过程摘要判断写哪里，再核实唯一写入的值来自哪个参数。这里没有实现任意源码的识别、链接和别名分析。调用者、参数顺序、外部调用的行为以及视图构造都是这份工程的前提。

底层七格初值为 `[8, i0, i1, i2, 8, 8, 8]`。`idx` 从第 1 格起，长 3。`data` 单独保存 10、20、30。`outside` 记录收到的值，返回这个值。`put` 的下标检查失败时不会写入。数据读取失败时则可能已经写入。入口要求索引为 i32，轮数在 0…3，偏置在 0…2。`Contract` 可以进一步收紧后两项。

| 记录名 | dst 起点、长度 | 特化条件 |
| --- | --- | --- |
| overlap | 0、3 | 完整范围 |
| small bias | 0、3 | 偏置至多 1 |
| one trip | 0、3 | 轮数至多 1 |
| separate | 4、3 | 完整范围 |
| short | 4、1 | 完整范围 |
| same start | 1、3 | 完整范围 |

`ranges.py` 在调用者的块图上解区间，`extract` 在这份 SSA 上找地址、加载和调用。打开 `results/optimize.txt`，对照 `original scan` 与两份 `lowered scan`。`t8.1` 是要不要重新读取的对象，`t9.1` 的操作数决定访问哪一行。旧偏移 0 和新偏移 2 在每种现场共享一次 `Builder` 会话。`hit` 是可能与写入相撞的循环下标。`returns False` 时，调用一旦发生就不能正常返回。`after` 给出正常返回时重读值的范围，`omit` 是允许省去检查的地址名。`redo` 列出新算出的缓存项，未包括重新取现场、生成及验证代码的代价。

`replay.py` 以每种契约允许的轮数、偏置及三个索引各取 −1 到 3 进行对照。`sweep` 先比较复用会话和新会话的结果，再比较直接模型、原 SSA、全部带检查的降低版与正确分派后的执行。共 15,500 组。`machine.execute` 在 `place` 里发现未经证明的越界时触发审计断言。它和返回给调用者的 `bounds` 是两类不同结果。`checks` 和 `loads` 分别计数执行到的两类指令，前后两列属于同一个源码版本。

`stale` 只在受检模型中故意混用新版写入和旧的读取替换，保留所有检查。事件与失败有两种独立的差异。`small bias version eligible` 演示偏置 2 被偏置上界为 1 的版本拒绝，由同一源码的未优化版执行。最后两行在两张视图起点相同时比较两个偏置，解释局部分析允许写出 4 而执行到不了那次写的原因。若更换了被调函数，优化版和后备版必须一起更新。

## 第 36 章　让同一份精度接受不同的检查

`study.py` 的 `old` 为第 12 章的低位与上界，`ends` 使用尾零扩展的连续低位及前导零，`parts` 使用部分积与区间。`best-product` 枚举的是乘积处的最佳掩码。每个使用点的 `always pass` 则来自整个表达式的具体输出。`even` 要求偶数，`row` 要求小于 8，`next` 先模 16 加一，再要求小于 8。每行第一列按输入模式对计数，第二列把每个程序的每对合法输入都运行一次。每次都核对 `deliver` 的返回值或拒绝。`gained` 和 `lost` 比较具体程序集合。`row and next gains` 再查两份增量是否相同。各自独有的例子先按允许的输入对数从小到大选，再按两个模式的字典序选。

在 `next` 下读 `missed` 一行。`partition` 按程序编号核对两端规则、部分积与区间、最佳掩码能删除的集合依次包含在后一个集合里，最后一个集合又包含在所有必过程序中。`rule` 列出用最佳掩码能补回的 60 项中的一个，`representation` 列出另外 57 项中的一个。可对照 `parts` 和 `best` 后的掩码，分别写出它们允许的额外乘积，再检查加一后的最高位。

可选运行 `python3 measure.py`。`results/time.txt` 保存预热后十二轮的执行顺序（三种方法的六种排列各跑两次）、每种方法按轮次排列的原始时间、中位数和单独开启 `tracemalloc` 时的字节数。计时包括计算事实、选择上界检查和生成结果字节表，不含准备输入与生成参照答案。机器负载会改变结果。

## 可选　运行框架对照

两套工具独立构建。没有工具链也可以直接看 `framework` 的输入、`results` 的 IR 和输出。以下命令仍在 `project` 目录执行，使用新的临时目录保存生成物。

### 在 MLIR 20.1.8 中改写并执行

指定 `MLIR_BUILD` 为带 CMake 配置、开发头文件与链接库的 LLVM/MLIR 20.1.8 构建目录，配好该版本依赖的共享库。`bin` 下需有 `mlir-opt` 和启用本机 JIT 的 `mlir-runner`。需要 CMake 3.20+、Ninja 和 C++17 编译器。

```sh
work=$(mktemp -d)
cmake -G Ninja -S framework -B "$work/build" -DMLIR_DIR="$MLIR_BUILD/lib/cmake/mlir"
cmake --build "$work/build"
python3 framework/check.py --out "$work/out" --bin "$MLIR_BUILD/bin" \
  --probe "$work/build/merge_facts"
```

`"$work/build/merge_facts" 3 framework/low.mlir` 将改写后的 IR 写到标准输出，事实与决定写到标准错误。这里只处理所附有定义的 i32 程序，循环有正常的非负轮数，不使用 poison、无效操作数或溢出标志。`low.mlir` 的循环只有初值 7，与 Python 例子的两个初值分开。`minimum.mlir` 依次试模式 0 至 3。先跑分析与改写，再加测试驱动，避免用测试常量偷换输入。`check.py` 降低到 LLVM 后执行，报告与直接期望值不符的次数。`sides.mlir` 用相同的区域结果分别做 `s & 1` 和 `1 & s`，把结果相加。只匹配到常量在右边的一项，两个输入仍都应给出 2。对照 `results/framework.txt` 的 MLIR 段和四份 `.mlir` 输出。

### 用 Triton 3.8.0 打印分组

`TRITON_OPT` 指向启用了测试 pass 的 `triton-opt` 文件。记录使用 Triton `c01b6774b1865984607d89d89d3a10833de92037`，工具报告 LLVM 23.0.0git。普通 Python wheel 未必提供该程序。

```sh
out=$(mktemp -d)
python3 framework/check.py --out "$out" --triton "$TRITON_OPT"
```

`groups.mlir` 的参数属性是调用者承诺。脚本运行 `--test-print-alignment`，核对标量选择和区域合流的连续性与整除性。可查 `results/axis.txt` 和 `results/framework.txt` 末尾。没有执行 GPU 内核。

## 结课独立实践

以上是共同实验。独立项目另选程序和命题，见课程第 36 章末。请保留自己生成的原始输入、改写和失败记录，另选目录存放，避免覆盖共同实验的对照。
