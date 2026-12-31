# MLIR 第 22–26 章　让分析决定一次变换

从 MLIR 实验整包解压出的 `examples/mlir/scalar-compiler/analysis` 开始。保留同级的 `dialect`、上级的构建文件和 `examples/mlir/ir-construction`。本组直接用教材方言，不依赖前面的独立题。

## 最短的一次追踪

只装了 Python 3 时，运行 `python3 check.py`，并排查看[步长 16](./results/step16.txt) 和[步长 8](./results/step8.txt) 的已有记录。这条命令没有编译程序。`stride` 从 32 开始，最多再加一次步长。观察 `%t` 低四位必为零的保证，哪一份记录中第一次读到 `multiple` 就把结果写死会出错？在[执行记录](./results/execution.txt)里找区分它们的输入。

要自己编译，用 Linux x86-64、Python 3、C++17、CMake 3.20+、Ninja、系统 C 编译器和完整的 LLVM/MLIR 20.1.8 构建。需要同版本头文件、库、`lib/cmake/mlir/MLIRConfig.cmake`、`mlir-tblgen`、`mlir-pdll`、PDL 支持、`mlir-opt`、`mlir-translate` 和 `llc`。把第一行换成本地路径。使用默认启用断言的 Python 模式。

```sh
export LLVM=/absolute/path/to/llvm-build
python3 check.py --build --compare
opt=../runs/analysis/course-opt
"$opt" inputs/stride.mlir --course-multiple --course-solve --course-trace
```

`--build` 在 `../runs/analysis` 配置 `COURSE_WITH_FLOW=ON`、构建 `course-opt`、运行各组对照。新生成的 IR、轨迹和可执行实验的中间文件在 `../runs/analysis/observed`。`--compare` 还会逐份核对 `results` 下的文本，使用单线程驱动，避免并行输出混排。若使用其他构建，先查具体差异。SSA 打印名和工作项次序不能当成跨版本保证。

<a id="在哪里读事实"></a>

## 别名查询和数据流传播的源码与记录

[Queries.cpp](./Queries.cpp) 负责查询和两项刻意改变测试程序的编辑。[Flow.cpp](./Flow.cpp) 中 `Forward` 和 `Fact` 提供一项标量性质，`Watch` 只记录轨迹。`--course-solve` 启动求解 Pass。其余数据流开关是该进程的选项，`--course-replace` 单独使用不会触发求解。IR 写到标准输出，记录写到标准错误。

```sh
"$opt" inputs/availability.mlir --course-availability
"$opt" inputs/loads.mlir --course-memory -o /dev/null
"$LLVM/bin/mlir-opt" inputs/loads.mlir --cse
"$LLVM/bin/mlir-opt" inputs/reuse.mlir --cse
"$LLVM/bin/mlir-opt" inputs/motion.mlir --loop-invariant-code-motion
```

`--course-availability` 只为给定菱形图准备。对照[修改前、保留的旧快照和重建值](./results/availability.txt)。`--course-memory` 按每个样例中两次读取之间的一条操作提问。比较 [fresh 与 quiet](./results/memory.txt) 和 [CSE 输出](./results/cse.mlir)。先比较[交换加数、交换除数和重排括号](./inputs/equality.mlir)在[结构判等后](./results/equality.mlir)分别剩下几项运算。[兄弟块、支配定义和两个条件区域](./results/reuse.mlir)分别检验可用性与死代码删除。对同一个 [motion 输入](./inputs/motion.mlir) 单独运行 [CSE](./results/dead.mlir) 与 [LICM](./results/licm.mlir)，不要把两次独立运行误读成一条管线。

## 从哪条路径得到上界

```sh
"$opt" ../dialect/inputs/join.mlir --my-use-bound
"$opt" ../dialect/inputs/join.mlir --course-solve --course-trace --course-replace
"$opt" inputs/paths.mlir --course-solve --course-replace
"$opt" inputs/loops.mlir --course-solve --course-trace
"$opt" inputs/calls.mlir --course-solve
"$opt" inputs/calls.mlir --course-intra --course-solve
```

- `use` 是实际访问操作时读到的状态。`first` 是观察者初始化时抄下的值。`notify` 表示订阅点被调度后重读，`visits` 计这些回调。`final` 在求解成功后另查。用 [late](./results/loops.txt) 找出过早替换的风险。
- 在 [paths](./results/paths.txt) 比选择相同而边的身份不同的两个函数。在 [calls](./results/calls.txt) 改变是否跟踪调用，再看[只移除一位调用者](./results/scope-of-call.txt)的结果。`--course-intra` 和删去 `@large` 是两次独立试验。

关闭跨过程跟踪时，本地调用也能进入 `visitExternalCall`。到第 34 章再用[转换工程](../conversion/README.md)的驱动打开 `--course-library99`。这个选项为指定签名的外部声明 `@clip99` 提供上界，不能给同名的本地定义套用。见[两种绑定的对照](../conversion/results/library-scope.txt)。
- `proved` 只说明该比较符合本组消费者的条件。`keep` 还可能是判定形式不受支持。整除性实验只观察、不替换。

## 亲手接入一种传递

先在自己的副本里把 `minimum` 中判空与判断 `Yes` 的两条语句对调，重新构建，解释编译期检查报告的性质。恢复后，把 `inputs/minimum.mlir` 中 `through_join` 的第二个来源从 99 改成 100，单独运行，比较哪一层的事实首先改变。为免混入其他函数，请把修改限制在这个函数里。改例时可省去 `--compare`，原脚本的断言仍针对原输入，建议把新输入另存一份。

```sh
"$opt" inputs/minimum.mlir --course-min=either --course-solve
"$opt" inputs/minimum.mlir --course-min=facts --course-solve --course-replace
"$opt" inputs/consumers.mlir --course-solve --course-edit --course-solve
"$opt" inputs/consumers.mlir --course-solve --course-replace --canonicalize
"$LLVM/bin/mlir-opt" ../dialect/results/join.mlir --int-range-optimizations
```

[四种最小值规则](./results/rules.txt)用相同的最终判定。`--course-edit` 只改 `@edit` 的限幅上端，改变了输入规格。对照[重算](./results/edit.txt)、[替换](./results/replaced.mlir)和[后续清理](./results/clean.mlir)。再看[展开后运行通用范围优化](./results/integer.mlir)的结果。

把 [feedback.mlir](./inputs/feedback.mlir) 中的两个分支画在纸上。第一次替换使条件变为常量，现在分别试第二次求解和直接规范化。对照[重算轨迹](./results/feedback.txt)与[清理结果](./results/feedback-clean.mlir)，找出第二次求解仍看不到的区别。`--course-replace` 对命令中的每个求解 Pass 都生效。

```sh
"$opt" inputs/feedback.mlir --course-solve --course-replace --course-solve
"$opt" inputs/feedback.mlir --course-solve --course-replace --canonicalize
```

## CPU 检验的范围

[check.py](./check.py) 复用第八章的导出和调用代码。需要执行的输入先做 `--my-expand`，检查没有遗留的教学操作，再把相应函数编到本地共享库。按函数比较整数结果与 `outside` 收到的整串实参。[执行记录](./results/execution.txt)只摘录能区分关键行为的输入。`version` 的编号按每组从零开始，`late` 的 0、1 是原版和改写版，`event` 与 `external` 的 0–3 依次是原版、改写版、关闭过程间传播的版本和删去 `@large` 的版本。

本组使用有效的标量输入、已初始化的普通内存和顺序执行，不运行实际除零的错误程序。已知数组形状、普通整数、接口报告准确是这些实验的前提。驱动只覆盖这里列出的方言子集，不能作为任意 IR 的合法化检查器。独立的下标检查项目需另建输入和判据。
