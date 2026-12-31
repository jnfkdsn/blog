---
title: MiniTensor 独立实践 · 为已有编译器接入一种新来源
description: 自选一种未支持的源行为，说明它如何进入现有图、哪些情况拒绝，以及如何独立检查翻译和执行。
outline: [2, 3]
---

# MiniTensor 独立实践 · 为已有编译器接入一种新来源

你要给已有编译器增加一个真实使用者。这位使用者能提供一份可以运行的源程序，却不能直接采用[当前的输入或结果约定](../FRONTENDS.md)。他希望继续使用已经部署的 CPU 运行时。维护者另有一个要求，收到错误报告后，应能在没有源框架的进程中复现数值库的行为。

[下载起步工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [第一项独立实践](./README.md) · [当前导入器](../mt/export.py)

## 先取得能够重复的起点

在 `examples/compiler-architecture/minitensor` 下工作。先保留一份还没有改前端的工程，按[构建说明](../README.md#构建编译器并生成第一份制品)设置 `LLVM` 和 `PATH`。下面两条路径只选一条。两个工具都叫 `mt-opt`，[构建时选入的放置实现](../CMakeLists.txt)却不同。

**接续第一项实践。** 在已有修改的工程里补齐第二阶段文件，保留自己的源码和反例。沿用第一项实践开启了 `MT_PRACTICE` 的构建目录。若换过工作目录，先按[第一项的配置命令](./README.md#建立两份可以对照的工具)重新配置。

```sh
cmake --build runs/student -j2
export MT_OPT="$PWD/runs/student/mt-opt"
python3 check.py --tool "$MT_OPT" --practice
```

这一步要能通过你修复后的回归。下载包里的实践起步版仍有已知错误。若尚未修复，可以先走下一条路径，单独研究前端。

**从参考版开始。** 在完整解压的工程里，按第一阶段手册配置 `runs/build`，保持 `MT_PRACTICE=OFF`。

```sh
cmake --build runs/build -j2
export MT_OPT="$PWD/runs/build/mt-opt"
python3 check.py --tool "$MT_OPT"
```

**两条路径从这里汇合。** 在同一个终端核对工具，再用它生成一份新库。给每次构建单独的产物目录。

```sh
echo "$MT_OPT"
grep '^MT_PRACTICE:BOOL=' "$(dirname "$MT_OPT")/CMakeCache.txt"
python3 test_frontends.py --tool "$MT_OPT"
python3 demo_frontends.py --tool "$MT_OPT" --output runs/start
```

使用 PyTorch 时继续按[前端手册](../FRONTENDS.md#编译一次-分开接入三个调用者)运行带 `--torch` 的两条命令，保留已选的 `MT_OPT`。自己写驱动时也要把路径传进去。下面可在当前目录单独核对一次。

```python
import os
import mt
from demo_frontends import DATA, SPECS, forward

fn = mt.compile(forward, inputs=SPECS, output="runs/direct",
                tool=os.environ["MT_OPT"])
assert fn(*DATA) == fn.source.reference(*DATA)
```

`MT_OPT` 在这里只是用来传递路径的变量。省略 `tool=` 或示范里的 `--tool` 会默认查找 `runs/build/mt-opt`，两个检查脚本省略 `--tool` 则跳过原生编译。`mt.attach` 只打开已有的库。换过工具后，重新生成并加载新目录里的 `model.so`。交接时把工具路径、构建选项、源码版本和这份库的路径一起交给同伴。

<a id="选择一项当前还会被拒绝的需要"></a>

## 选择一项现有导入器尚不支持的源模型需求

从你实际遇到的源模型出发，或选一个方向。可以改变参数由谁提供，可以支持另一种有明确结构的返回形式，也可以接入一种能在特定前提下由第一阶段的三种运算表达的源操作。选一项就够。用[原有示范](../demo_frontends.py)已经覆盖的字典换两个键，无法检验新的翻译规则。

先写下你接受的最小程序和一个十分相似却应当拒绝的程序。让使用者给出可独立判断的期待行为。尤其要写清输入和状态从何而来，返回的哪些对象允许写入，下一次调用还能否看见上一次的结果，以及要求采用哪种数值解释。若发现当前公共表示表达不了某项关键要求，可以收窄范围并说明界限。

## 用同一条后端路径交付

让新来源交出能够独立编译的 `.mlir` 文件和调用说明。保持当前核心语言、`mt_run_v1` 和运行时不变。转换不适用时，要能追到源位置或绑定项。不能把源模型直接执行的结果填进输出，或在背后继续调用源框架来计算编译区域。

留下一对**图内数值相同、外部约定不同**的调用。用实际程序说明在哪一层可以共用实现，哪一层必须区别对待。给出一个会使错误的共享暴露出来的观察，保存失败时可以检查的证据。若选择不复用某份库，说明这种拒绝是语义所要求，还是这一版系统的取舍。

## 交给另一位维护者

提交自己的源程序、编译器改动、原有路径的回归结果、接受与拒绝的范围、生成的图与绑定后的两批数据。保留实际命令和所需环境。让另一人可以只凭图、数值输入与公共工具重放一次调用，再让他根据你的入口说明检查源观察。准备一个能区分“翻译有误”和“图正确而生成代码有误”的例子。

最后指出一次通过现有测试仍不够的地方。说明你会保留哪条局部对应关系来支持后续变换。参考测试只核对已有子集，你的新规则需要自己设计检验。
