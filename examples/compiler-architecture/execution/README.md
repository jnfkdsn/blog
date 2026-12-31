---
title: 执行计划、独立装载与失败恢复
description: 核对一张双输出图的计划与地址，在同一份共享库上执行三种控制程序，观察一次有回调的失败。
outline: [2, 3]
---

# 执行计划、独立装载与失败恢复

[下载完整架构实验](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [第 16 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/execution/hosts) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/execution/practice)

先在一张表上判断有没有可能交付，再让一对真实内核运行。最后，试着只凭客户端收到的数组判断是否应该重试。若身边没有 C 编译器，也可以拿[命令记录](./results/native.txt)做后两次判断。

## 检查一个尚未执行的程序

完整解压，使用 Python 3.10+ 标准库。保留 Python 与 C 的断言。

```sh
cd examples/compiler-architecture/execution
python3 plan.py
python3 test_plan.py
python3 generate.py
```

[第一份输出](./results/plan.txt)按顺序展示 `PAIR、ONE、INPLACE`。例如 `c=_` 表示这个位置已经可用，但没有建立任何可读内容。`c=Y` 表示原位更新后该处已经是最终值。只交付 $Y$ 时，一条路径单独释放乘积，一条路径转交它占用的区域。

[verify](./plan.py)检查固定版本的两个输入矩阵和一个偏置上的小型直线计划。`dot` 只识别 $A,W$，`post` 只认识 $C,B$。它不具备验证任意计算图的能力。尝试在 `dot` 后面插入 `free c` 再 `alloc c`，检查下一次读取的诊断。还可以单独运行 `bind`。参数为五对字节起点和规定字节长度，地址只在纸上比较，不解引用。真实 C 接口的 `count` 按元素计。

[生成器](./generate.py)只接受这里的固定 `PAIR`，并在构建时把经过验证的五步翻译成[直接宿主、区域函数和两张表](./results/calls.txt)。三者共用一对函数。单输出和原位属于上面的计划实验，没有重用双输出库假装执行它们。第 16 章另外对照的两份 VM 制品来自[第一组 TVM 实验](../boundaries/README.md)，其中偏置和激活分两次调用。

<a id="在两个文件的目录中运行"></a>

## 只带客户端与共享库，检查独立装载

本次使用 Linux x86-64、常规 IEEE FP32 环境、支持 C11 的 GCC 和 binutils。保持默认舍入、关闭乘加收缩。输入都选用可精确表示的小整数。[驱动](./native.py)不需要 MLIR、TVM 或 Python 扩展。可不加 `--build` 让它使用临时目录。以下命令保留产物，请给一个尚不存在的目录。

```sh
python3 native.py --build runs/control
cd runs/control/deploy
readelf -d client
nm -D --defined-only pair.so
./client ./pair.so pair_v1
```

[客户端](./client.c)只装入自己编译的可信库。它把打开失败、入口不存在和实际执行分开。驱动另测 `./missing.so` 和 `pair_v2`，分别预期进程退出码 3、4。`pair_v1` 才按[同一份头文件](./pair.h)发起调用。一个同名符号不保证符合这个原型，不能拿未知接口来试。

先读每组 `new request`。完成一次调用，解释器派发 5 次，混合版本派发 3 次，直接版本 0 次。三者都完成一次乘法和一次后处理，换偏置以后 $Y$ 都变为 $[0,3,0,21]$。检查的是 C 代码中显式执行的分派计数，不用它推断硬件分支或性能。再看 `wrong layout`。同样长的一份转置权重交给没有步长字段的接口，参数检查通过，结果却变了。

## 从一次有副作用的失败恢复

[库实现](./pair.c)的 `stage` 选择是否先用私有数组，`stop` 让后处理在第一项写完后返回错误。两种路径都建立相同的固定大小帧，实验不测栈空间节约。`Report` 和回调状态与五个数组分开。观察者只同步记一次通知，不重入、不改写参与计算的数据。

读同一组内的四行。`pc` 是进入的最后一步，`dispatch` 只算解释器，`dot、post` 记录进入而非成功完成。`commit` 是经过交付的次数。它们按调用清零。`events` 从本组开头累计。

1. `exposed stop` 和 `staged stop` 都没有成功。先数公开数组中有多少项变化。
2. 把 `staged stop` 和 `observed stop` 对照，检查输出相同时外部是否知道得一样多。
3. `unsafe retry` 故意违反只通知一次的要求。比较两次尝试合起来的事件历史与直接成功一次的区别。这条记录专门保留了错误的恢复行为。

结果对照只覆盖同步失败，假设请求独占输出、内存复制保证完成，调用者遵守实际容量和寿命要求。要研究另一套返回协议，可回到[本组独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/execution/practice)。
