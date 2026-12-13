# TVM 课程实验

以下脚本和 results/ 下的同名 .txt 配套。各组文件放在同一目录，按需运行。前一章的运行结果不用作后一章的输入。

使用带 LLVM 的 Apache TVM v0.20.0（1c60502cfba5ca4ed948e07bf6c064426418187d）、LLVM 14、NumPy 1.26.4、Linux x86-64 CPU。验证时设置 TVM_NUM_THREADS=1、OMP_NUM_THREADS=1 和 OPENBLAS_NUM_THREADS=1。第 2 章另用 PyTorch 2.7.1 CPU。第 6、7 章需要本地 C++ 工具链。例子中的 NumPy 与 TVM 数组均在 CPU 上。

| 章节 | 运行命令 | 同目录还需要 | 记录里先看哪里 |
| --- | --- | --- | --- |
| 01 | python first_build.py | 无 | [3] 和 [4] 的输出参数 |
| 02 | python import_relax.py | 无 | [3] 与符号模型的行数 |
| 03 | python fusion.py | first_build.py | 比较 OneColumn 和 FullBias 的 [2] 与 numerical calls |
| 04、05、07 | python loops.py | 无 | [2] 拆分初始化，[3] 选一种宽度，[5] 搬运，[6] 写回 |
| 04、05 | python block.py | loops.py | [1]、[2] 的条件清零，[3] 读区域，[4] 缓存，[5] 部分和 |
| 05、07 | python runtime.py | first_build.py、fusion.py | [2] 选择 zero 或 inline，查 LLVM wrapper 和 VM，[4] 和 [5] 对比双输出的两种调用 |
| 05、06、07 | python placement.py | first_build.py、fusion.py | K 为 3 和 64 时比较 [3] row 与 [4] column 的更新数和 LLVM 循环 |
| 06 | TVM_NUM_THREADS=1 python compare_schedules.py | loops.py、selection.py、first_build.py | 核对每份构建输入，再看末尾的同进程九轮计时 |
| 06 | TVM_NUM_THREADS=1 python apply_record.py | first_build.py | 比较实际融合函数应用记录前后的两份模型 |
| 06 | TVM_NUM_THREADS=1 python selection.py | first_build.py | [1] 最佳记录与循环，[2] 注册前后，[3] 提取的函数 |
| 08 | python investigate.py | first_build.py、loops.py | [1] 提前和延后改写，[2] 实际构建输入，[3] 错误注入 |
| 08 | python compare_bindings.py | 无 | 找到 main 的变化，再对照实际调用和实参地址 |
| 08 | python handoff.py | first_build.py、fusion.py、runtime.py | 比较 ReturnAdded 和 Mixed 两个版本的 VM 及两项返回值 |

block.py 有意把一个归约轴声明为空间轴，脚本会检查错误结果是否等于最后一项乘积。placement.py 中只为便于阅读省掉了 LLVM 调试指令。handoff.py 在新进程运行，记录同时检查库回调、实参和输出。

import_relax.py 故意触发非法广播，退出构造过程时可能多一条 BlockBuilder 警告。selection.py 请在新进程中运行，它会在临时目录调优并在本进程注册函数。配套输出从最后一轮汇总开始，省略实时进度。重新计时可能改变排名和选中的循环。runtime.py 在临时目录导出后重新加载共享库。编译产物和记录不作为机器性能保证。

apply_record.py 在独立临时目录测量一份实际模型内联调度。保存输出从 [replay] 开始。另两份脚本 compare_schedules.py 和 selection.py 各自用独立的临时目录搜索八次。前者在保存的输出中从 [comparison] 开始，包含新选中的程序与七个基准的同条件复测。后者保存另一轮的候选排名与调度决定。两份计时不能合并。本次同进程对照用 Ryzen 9 7945HX，计时未锁频或绑定 CPU 核。LLVM 片段、调度选择、用时与本地环境有关。

再次在同机新进程运行 compare_schedules.py 得到 results/compare_schedules_repeat.txt。两份输出均从 [comparison] 开始，保留搜索选中的循环和另外七份构建输入，方便区分候选变化和计时波动。
