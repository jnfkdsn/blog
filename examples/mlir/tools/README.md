# 第 59–62 章　开发调试与交付工具

[故障输入](report.mlir) · [合并与展开](Passes.cpp) · [编辑器](edit.py) · [版本实现](Advance.cpp) · [两个注册入口](plugin.cpp) · [动态定义](dynamic.mlir)

在实验包的 `examples/mlir/tools` 目录工作。从 17 出发，走两步，每步跨四项，再退一项。`@lookup` 应当返回 24。`my-mix` 是专供复现的错误 Pass。所有 i32 计算都保留低 32 位，带符号显示。这里的 `my` 是这组工具单独定义的方言，与限幅工程分别运行。

## 不安装编译器也可以先查什么

```sh
python3 check.py
```

Python 3.10+，只用标准库。读随书记录，并按 $a(s-t)$ 在模 $2^{32}$ 下是否为零重算 48 个输入中有多少会暴露原始错误。它不执行 C++ 或重新运行 MLIR。可以先从[两次移动](results/adjacent.mlir)和[错误合并](results/mixed.mlir)各自的 return 反查到起点，再对照[修复结果](results/combined.mlir)与[四次实调记录](results/debug.txt)。

## 重新构建

实测 Linux x86-64，LLVM 与 MLIR 源码 `llvmorg-20.1.8`，断言开启，RTTI 关闭。CMake 3.20+、Ninja、`/usr/bin/clang` 与 `/usr/bin/clang++`。需要有 CMake 开发配置、MLIR C API、支持插件并能导出所用符号的 `mlir-opt`、X86、`mlir-runner` 和官方 Python 绑定。只加载自己信任的插件和输入。

若已有这一套开发构建，设 `LLVM` 为构建树的绝对路径，`PYMLIR` 为构建 Python 绑定时的解释器绝对路径。新建工具链时从同一目录执行下面一组命令，`SRC` 指向 [LLVM 源码根](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8)，`LLVM` 选一个新的独立构建目录。使用与项目相容的编译器和链接器，按内存调整并发数。仅重建教学工程无需每次重建 LLVM。

```sh
python3.12 -m venv runs/venv
export PYMLIR="$PWD/runs/venv/bin/python"
"$PYMLIR" -m pip install -r python-requirements.txt
cmake -G Ninja -S "$SRC/llvm" -B "$LLVM" \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=Native \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=OFF -DLLVM_ENABLE_PLUGINS=ON \
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
  -DPython3_EXECUTABLE="$PYMLIR" -DPython_EXECUTABLE="$PYMLIR"
cmake --build "$LLVM" -j2 --target mlir-opt mlir-tblgen mlir-runner \
  MLIRPythonModules MLIRCAPIIR MLIRCAPIFunc MLIRCAPIArith MLIRCAPITransforms
```

在实际运行的终端中导出变量，避免使用其他发行包中的同名 `mlir` 模块。

```sh
export LLVM PYMLIR
export PATH="$LLVM/bin:$PATH"
export PYTHONPATH="$LLVM/tools/mlir/python_packages/mlir_core"
"$PYMLIR" -c 'from mlir import ir; print(ir.__file__)'
python3 check.py --build --compare
```

[驱动](check.py)把构建和新记录都放进 `runs/`。`--build` 会执行全部实验，加上 `--compare` 再逐字对照十份记录。不同构建树之间不要复用 `runs/build` 的 CMake 缓存。遇到插件符号解析问题，核查两端是否来自同一构建、宿主是否动态导出了所需符号。实测的 LLVM 开发构建另启用了 NVPTX，本组没有设备代码。

## 59　从原报告重现两种差别

```sh
opt=runs/build/opt2
pipe='builtin.module(canonicalize,my-mix,canonicalize,my-expand,canonicalize)'
"$opt" report.mlir --mlir-disable-threading --pass-pipeline="$pipe" \
  --dump-pass-pipeline --mlir-print-ir-after-all -o runs/out.mlir 2>runs/trace.txt
"$PYMLIR" shrink.py
python3 interesting.py runs/small.mlir
python3 interesting.py results/adjacent.mlir
```

第一次应输出 `keep`，第二次 `discard`。[判据](interesting.py)同时检查直接展开、跳过前缀和原故障路径。缩减只尝试删除顶层单块函数和绕开加零，输入范围限随书样例。`my-combine` 不参与判据，留到回归时检查。`runs/snapshot.mlir` 是对成功管线运行 `--mlir-generate-reproducer` 的产物。先直接打开看返回值，再用 `"$opt" --run-reproducer runs/snapshot.mlir`。它与保留变换前程序的 `runs/small.mlir` 有何区别？

第 59 章的四次 JIT 运行都以常量折叠后的函数为输入。另 48 个共享第一项的函数比较折叠结果与独立整数参照。驱动检查修复后确实还剩一次返回所用的移动。它没有进行性能测量。

## 60　对齐三个编辑入口

```sh
runs/build/edit-c < results/expanded.mlir
runs/build/edit-cxx results/expanded.mlir
"$PYMLIR" edit.py results/expanded.mlir
```

固定单块输入中，把加法的右输入从 7 改接到新建的 8。沿 [C](edit.c)、[C++](edit.cpp) 和 [Python](edit.py) 的定位方式找出哪一行转移所有权，哪一行改变结果。Python 还输出空管线、显式删除和重新查找的[记录](results/edit.txt)。三个工具只处理约定输入。不要在 C 中试读已销毁对象。

在每条命令末尾加 `--trace-edit`，编辑器会在清理前把当前模块打印到标准错误，标准输出仍保留原来的结果。完整驱动把这三份快照分别存到 `runs/c-before.mlir`、`runs/cxx-before.mlir` 和 `runs/python-before.mlir`。在同一环境中可以单独重查。

```sh
"$PYMLIR" check_edit.py
```

[检查器](check_edit.py)用官方绑定读回每一份模块，顺着返回操作数核对加法结果和两个有序输入，分别核查 7 留下但无人使用和 7 已删两种情况。它还在副本上交换加数，或让函数直接返回 25。这两个反例都应在折叠前被拒，交给规范化后却都返回 25。快照只记录编辑后的关系，不能证明工具内部按哪条路径完成了编辑。

## 61　手工重放一对读写者

```sh
runs/build/opt1 old.mlir --emit-bytecode -o runs/old.bc
runs/build/opt2 runs/old.bc --my-expand --canonicalize
runs/build/opt2 old.mlir
```

第二行返回的 IR 中应有 19。最后一行预期失败，文本没有第一版的版本记录。另用 `--emit-bytecode-version=0` 生成旧制品，比较两版工具读它时能否得到 19。格式 0 不携带方言版本。交换双方或指定格式 5 时可对照[记录](results/versions.txt)。`runs/build/resource runs/full.bc` 能从[步幅表](table.mlir)取得 4、1，`runs/build/resource runs/key.bc` 缺少数据，预期非零退出。

`--build` 还会逐份生成两版工具的格式 6 文件。下面从偏移 16 读出方言节的开头，和[写入记录](results/versions.txt)对照。两个文件分别来自 `old.mlir` 和缩减后的 `runs/small.mlir`，只在这两个输入和固定构建上预期相同的位置与字符串编号。

```sh
od -An -tx1 -j16 -N10 runs/my1-format6.bc
od -An -tx1 -j16 -N10 runs/my2-format6.bc
```

## 62　分别控制输入定义与优化能力

```sh
runs/build/registry
lib=runs/build/Advance.so
mlir-opt --load-dialect-plugin="$lib" --load-pass-plugin="$lib" \
  '--pass-pipeline=builtin.module(my-expand,canonicalize)' results/small.mlir
mlir-opt --irdl-file=dynamic.mlir discard.mlir --canonicalize
mlir-opt --load-dialect-plugin="$lib" discard.mlir --canonicalize
```

最后两次比较留下的移动数。驱动也把两个合并 Pass 分别交给三种定义环境。遇到同名但缺少静态定义的操作，合并跳过，展开拒绝。建议再把第二条命令里的两个选项分别移除，核对失败出现在文件解析还是管线构造。使用管线文本，在这套工具上直接写 `--my-expand` 作为插件命令行选项会被拒绝。动态与静态定义分别启动进程。对照[加载记录](results/plugins.txt)中旧字节码、零步幅与共享约束变量的结果。`runs/same.mlir` 是把两个整数属性接到同一个变量的版本，冲突诊断可能先列 2 或先列 4。

再固定 `opt1` 和 `old.mlir`，只改容器格式。下面六次读取中有四次预期给出诊断，请在允许单条命令失败的交互式终端逐项观察。

```sh
for fmt in 0 6; do
  file="runs/my1-format$fmt.bc"
  mlir-opt --allow-unregistered-dialect "$file"
  mlir-opt --irdl-file=dynamic.mlir "$file"
  mlir-opt --load-dialect-plugin="$lib" "$file"
done
```

对照格式 0 的通用输出与格式 6 的静态插件输出，查看 `step` 在哪一份里出现。把后者再交给专用展开和常量折叠，驱动核对返回 19。

独立实践另建工程，保留这套输入和两版工具作为参照。实验没有实现实践中的 `my.skip`。
