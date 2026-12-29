---
title: 动手扩展限幅操作的范围模型
description: 修改外部模型并重建工具，沿着上界查询、比较消除与 CPU 返回值检查一次改动。
keywords: 方言开发、外部模型、保守近似、范围分析、StaticBounds、course-opt、随文实验
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import ProjectMap from './ProjectMap.vue'
</script>

# 动手扩展限幅操作的范围模型

同事给出的上界一定要恰好能取到吗？假设一项分析只能把上界报到相邻的偶数。限幅实际最多得到 99，分析却要报 100。用这份答案会错算，还是只会少做一次优化？

这次自己给 `course-opt` 加一个 `coarse` 选项。用它重新编译[第 19.3 节的两个函数](./consumer.md)。保留原来的精确模型作对照，最后把两份程序都交给 CPU。

## 先确定要改哪个文件

从[实验中心](../../../../../examples/labs/index.md#mlir)取一份完整工程，在副本的 `examples/mlir/scalar-compiler/dialect` 目录中工作。按照[手册](../../../../../examples/mlir/scalar-compiler/dialect/README.md)设置 `LLVM` 和 `PATH`，先让原工程在本机通过一次回归。

```sh
python3 check.py --build --compare
opt=../runs/dialect/course-opt
"$opt" inputs/bounds.mlir --my-model=exact --my-report --my-use-bound
```

第一次构建会生成不少文件。在这些文件里搜索 `getMaximum`，既能找到接口声明，又能找到转发方法。沿着下面两条线路找，先确定一条操作如何取得自己的 C++ 类，再看运行时谁给它补上范围知识。

<ProjectMap />

这次 `my.opaque_clamp` 的字段、合法性和运行时含义一项也没变。`StaticBounds` 已有查询上界的方法。要换的是[外部模型](./models.md)对这项查询的回答。它和使用它的 `Prove` 恰好都在 [Passes.cpp](../../../../../examples/mlir/scalar-compiler/dialect/Passes.cpp) 中。只改回答的一方，才看得清同一个推理过程换了依据后有什么不同。

## 把奇数上端向上放宽

记实际闭上界为 $h$，报告值为 $U$。偶数保持原值。奇数向上加一，唯独有符号 i32 的最大值 $2^{31}-1$ 保持不动。先用纸笔试算 $-3$ 和 99。负数也必须朝数轴的右边移动。

打开 `Passes.cpp`，在文件开头的枚举中加一个取值。

```cpp
enum Model { Off, Exact, Coarse, Wrong };
```

在紧接着的 `llvm::cl::values` 列表里，将这条选项插在 `Exact` 与 `Wrong` 之间。保留末尾逗号。

```cpp
clEnumValN(Coarse, "coarse", "Conservative upper bound"),
```

找到 `Bounds::getMaximum`。在读出 `hi` 之后、原来的 `return` 之前插入两行。

```cpp
if (model == Coarse && hi % 2 != 0 && hi < 2147483647)
  return hi + 1;
```

C++ 中 `-3 % 2` 是 $-1$，所以用余数非零判断奇数。`hi` 在 C++ 里已经是 `int64_t`，最后一个条件是为了让报告仍落在 i32 的值域内。模型挂接处已有 `model != Off`，新选项也会走这条路径。无需编辑生成的 `.inc` 文件。

现在可以证明这点改动是否可靠。任取操作允许的输入 $x$，其限幅结果 $v$ 满足 $v\le h$。每个分支都满足 $h\le U$，故只要消费者证明了 $U<100$，就有 $v<100$。反过来，$U=100$ 时，单凭这个上界已经分不清 $h=99$ 和 $h=100$。这正是要交给新工具的两个输入程序。

## 检查查询结果和保留下来的比较

```sh
cmake --build ../runs/dialect --target course-opt -j2
"$opt" inputs/bounds.mlir --my-model=coarse --my-report --my-use-bound
```

如果工具不接受 `coarse`，先核对构建目录与 `"$opt"` 指向的文件。若接受选项却报告 `bounds=unknown`，再去查接口挂接。能读到区间以后，分开看 `--my-report` 写到标准错误的报告和标准输出中的函数体。报告只写操作名，不带函数名。这份输入中两个函数各有一条限幅，第一行对应 `@known`，第二行对应 `@border`。

| 函数 | `exact` 报告 | `coarse` 报告 | 精确模型后的 `cmpi` | 粗略模型后的 `cmpi` |
| --- | --- | --- | --- | --- |
| `@known` | $[-4,99]$ | $[-4,100]$ | 换成真 | 保留 |
| `@border` | $[-4,100]$ | $[-4,100]$ | 保留 | 保留 |

在 `@known` 的报告里读到 100 以后，回到打印出的 `my.opaque_clamp` 看它的 `upper` 属性。那里还应该是 99。如果这里也成了 100，程序本身就被改了。

## 将限幅值与比较结果分别交给调用者

只看 `@known` 的布尔结果还不够。例如把上端 97 错改成 98，无论输入多大，限幅结果仍然小于 100。[随文检查程序](../../../../../examples/mlir/scalar-compiler/dialect/guided.py)多构造了一个 `@raw`，用同样的输入和属性直接交出限幅值。脚本保留 `@known` 这个函数名，依次换入五个上端。换到 100 时，就重现了 `@border` 的计算。每个版本分别展开、编译，再调用 `@known` 和 `@raw`。

```sh
python3 guided.py
```

先看 `hi=99` 的两行。`cmp` 数的是展开前剩余的比较。末两项来自展开后的函数调用。

```text
exact  hi=99 upper=99 cmp=0 raw(100)=99 known(100)=1
coarse hi=99 upper=100 cmp=1 raw(100)=99 known(100)=1
```

再看 `hi=98`。即使选择粗略模型，比较也会消失。这个对照排除了另一种看似合理的实现错误，即只要选了 `coarse` 就彻底关闭优化。脚本还检查负奇数、100 和 i32 最大值，各自用八个输入对照原来的限幅公式。

到这里，查询报告说明接口真的变了，IR 说明消费者确实使用了新答案，调用结果检查这次修改有没有意外改变计算。有限次实调能揭露实现错误。保证所有输入上都可以信任这个上界的理由，仍是前面那条 $v\le h\le U$。
