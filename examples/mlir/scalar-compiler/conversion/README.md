# MLIR 第 27–34 章　跨方言转换与标量编译器

解压 MLIR 整包，进入 `examples/mlir/scalar-compiler/conversion`。保留相邻的 `ir-construction`、`traditional` 与本工程里的 `dialect`、`analysis` 等目录。只下载本页或 `compiler.py` 缺少前端、驱动与运行库。

## 让程序从源文件跑到 CPU

只读已有观察，运行 `python3 check.py`，需要 Python 3.10 或更新版本的标准库。先看 `probe(1,20)` 两次记录里的差，再看 `border(0,120)` 最后一条外部调用。这里只检查随书记录，没有构建代码。

自行编译用带开发库的 LLVM/MLIR 20.1.8 构建目录。需要 `bin` 中的 `mlir-opt`、`mlir-translate`、`mlir-tblgen`、`mlir-pdll` 和 `llc`，以及 `lib/cmake/mlir`、PDL 支持与本机目标。使用 Linux x86-64、CMake、Ninja、C++17 工具链、`cc` 与支持 `-z defs` 和 `-Bsymbolic-functions` 的 ELF 链接器。

```sh
export LLVM=/absolute/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
python3 compiler.py inputs/decide.toy 1 120
```

末条应得到 `tree = base = fast (7, [120, 99, 7])`。再将条件换成 0，只改这一个输入。`--build` 配置 `../runs/conversion`，生成 `from_tree` 与 `course-opt`，运行本页实验。`--compare` 额外逐份比对 `results/` 的文本，换版后应先分清打印变化和语义差异。正常编译不会覆盖归档。独立执行 `compiler.py` 后的产物在 `../runs/conversion/observed/local`，下次会复用这个目录。每次重写 `proof.txt`，没有需要报告的比较时文件为空。连续装载使用临时新路径，脚本也检查旧句柄仍对应原来的程序。

驱动只针对可信的课程样例。入口接受一份函数，使用未占用的小写名字，签名为 `(bool, i32) -> i32`，限于第八章支持的条件、常量、赋值、返回和 `outside`，排除加法与循环。外部传入两个有符号 32 位整数，条件以非零为真。每次调用最多 64 个外部事件，比较前清空，超出就拒绝。示例按单线程运行。`base` 与 `fast` 共用前端及后端，后者多一次上界分析、改写与清理。没有作性能比较。

## 按一条边排查转换

在本目录设置 `opt=../runs/conversion/course-opt`，以下命令都使用 `--build` 得到的同一个工具。`--course-steps` 会打印尝试和插入通知。标有“预期失败”的命令请单独执行。

```sh
opt=../runs/conversion/course-opt
"$opt" inputs/target.mlir --course-convert --course-mode=partial --course-steps
"$opt" inputs/signatures.mlir --course-signatures
"$opt" inputs/range.mlir --course-convert
"$opt" inputs/range.mlir --course-convert --course-disable=branch  # 预期失败
```

- 第 27 章把 `partial` 改为 `analysis`、`recursive` 和 `full`，最后一项会失败。另试在部分转换中关闭 `--course-disable=clamp` 所指的模式。用 [target.txt](results/target.txt) 区分保留和跳过。旧的 `--my-expand` 仍可单独展开两种操作。
- 第 28–29 章在 [signature.txt](results/signature.txt) 里查第四个参数的起点。将 `branch` 换成 `call`、`return`、`region`，与 [omissions.txt](results/omissions.txt) 对照。再把输入换成 `../dialect/inputs/join.mlir`，去掉禁用选项，对照 [scope-base](results/scope-base.mlir) 和先做 `--course-solve --course-replace` 的 [scope-fast](results/scope-fast.mlir)。

```sh
"$opt" inputs/mixed.mlir --course-convert --course-hold=user --course-steps
"$opt" inputs/mixed.mlir --course-convert --course-hold=def --course-bridge=defer
"$opt" results/keep-user.mlir --course-convert
mlir-opt inputs/roundtrip.mlir --allow-unregistered-dialect --reconcile-unrealized-casts
"$opt" inputs/pair.mlir --course-convert --course-swap-pair
"$opt" inputs/read.mlir --course-convert --course-path=try --course-steps
```

- 第 30 章将 `defer` 换成 `missing`，预期物化失败，另加 `--course-mode=analysis` 也会失败。看 [bridges.txt](results/bridges.txt)。`roundtrip` 使用未注册的范围类型只为演示往返消解。真正限幅看 [read.mlir](results/read.mlir)。再读 [折叠对照](results/fold.txt)，那里直接转换两条临时操作。

尝试让完整转换重复三遍。下面在同一份规范化输入上保留整个 `arith` 的静态许可，随后恢复对 `select` 的类型检查。

```sh
"$opt" inputs/select.mlir --canonicalize | "$opt" --course-convert --course-open-select
"$opt" results/select-open.mlir --course-convert --course-open-select
"$opt" results/select-high.mlir --course-convert --course-disable=select  # 预期失败
"$opt" results/select-high.mlir --course-convert
```

[各轮计数](results/select.txt)来自 `check.py`。另用 `inputs/attributes.mlir` 检验签名参数的附注，输出 [misplaced-attrs](results/misplaced-attrs.mlir) 保留了应由转换作者单独处理的位置问题。
- 第 31、33 章先从 [normal](results/normal.mlir) 和 [swap](results/swap.mlir) 各找出两处包的来源，再对照 [pairs.txt](results/pairs.txt)。故障选项故意交换分量。这里只支持空元组和两个 `i32`，`cf.br` 可以传送展开值，`cf.cond_br` 的两条边在样例里不携带待转换实参。
- 第 32 章把 `try` 换成 `direct`、`staged` 与 `blocked`。最后一项预期失败，加 `--mlir-print-ir-after-failure` 对照 [回退后的模块](results/rolled-back.mlir)。[路径记录](results/paths.txt)只统计尝试，未计时。

## 第 34 章的两个观察位置

先在 [tree](results/decide-tree.mlir) 找到本次要识别的比较和出口，再读 [high](results/decide-high.mlir)、[fast](results/decide-fast.mlir)。分别修改 `decide.toy` 的副本。第一份将两处 99 换成 100。第二份从原始版本只删除内层的两条限幅判断，保留 `t = outside(t)`。每次用 `compiler.py` 编译后，在 `proof.txt` 查合流处结论，再去 `fast/host.ll` 找记录 404 的路径。[执行记录](results/execution.txt) 中 `forced true` 只在故障实验启用。

再看 [library.mlir](inputs/library.mlir)。运行 `"$opt" inputs/library.mlir --course-solve --course-replace`，再加 `--course-library99`。只在保证链接 [library.c](library.c) 里这份 `clip99` 契约时开启。将 [分析日志](results/library.txt) 和实际链接的实现对齐。这是另一个独立对照，不属于 `decide` 的调用链。

第二处观察放在可装载的函数入口与事件记录。跟踪 `base/`、`fast/` 的 `converted.mlir → host.mlir → llvm.mlir → host.ll → code.o → code.so`。重新编译时看 [compiler.py](compiler.py) 中的 `deliver`，有意漏掉运行库的失败由 [check.py](check.py) 单独检查。`--build` 的 1187 次本机核对包含投影错位、刻意的错误优化、原始前端和前面各组的调用，并非 1187 个互不重复的源程序。

最后在个人副本中完成第 34 章的双接口实践，保留旧入口和自己的首次分歧。原有脚本没有实现第二个接口。
