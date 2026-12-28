---
title: 用一个共享库分别加载方言与 Pass 插件
description: 改变同一编译命令的两个回调，辨别工具加载失败、未注册的操作与查不到的 Pass。
keywords: MLIR 插件、load-dialect-plugin、load-pass-plugin、Pass 注册、动态链接
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import PluginPair from './PluginPair.vue'
</script>

# 用一个共享库分别加载方言与 Pass 插件

到这里为止，`opt2` 在构建时就链接了 `my` 的实现，并在主函数里注册了可选 Pass。给已有的 `mlir-opt` 增添同样的能力，还可以走动态加载这条路。下面整个实验只生成一份插件 `Advance.so`。

## 同一文件导出两个入口

打开[插件源码](../../../../../examples/mlir/tools/plugin.cpp)。每个入口都交给宿主一份信息，里面包括插件 API 版本、名字、版本字符串以及供宿主调用的注册函数。

| 宿主查找的导出符号 | 注册函数做什么 | 后来谁要用到它 |
|---|---|---|
| `mlirGetDialectPluginInfo` | 把 `MyDialect` 的构造方法加入方言登记表 | 读取 `my.advance` 的上下文 |
| `mlirGetPassPluginInfo` | 执行 `registerAdvancePasses` | 按名字构造管线的解析器 |

操作系统把库装入进程，使其中的代码可用。到底执行哪个登记动作，还取决于宿主去找哪个入口。可分别查看[方言加载器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Tools/Plugins/DialectPlugin.cpp)和 [Pass 加载器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Tools/Plugins/PassPlugin.cpp)，再在[命令行驱动](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Tools/mlir-opt/MlirOptMain.cpp)中查两处 `register…Callbacks`。

## 逐项删去加载选项

以下命令针对已经生成的缩减文件。用同一份 20.1.8 开发构建提供的 `mlir-opt`。

```sh
lib=runs/build/Advance.so
mlir-opt --load-dialect-plugin="$lib" --load-pass-plugin="$lib" \
  '--pass-pipeline=builtin.module(my-expand,canonicalize)' results/small.mlir
```

<PluginPair />

只给方言插件，文件可以读入，管线却找不到 `my-expand`。只给 Pass 插件，`my-expand` 已经有了构造方法，输入仍会在解析时失败。若还打开 `--allow-unregistered-dialect`，输入能进来，展开阶段却会给出一条新的诊断。下一节将让动态定义也读进同一份输入，比较这两种情况。

使用 `--pass-pipeline` 还有一个具体好处。在本构建上，若把管线改为直接在命令行写 `--my-expand`，即使两个加载选项都在，命令行仍报告未知参数。注册到 Pass 名字表和把这个名字作为独立的命令行选项接受，涉及不同的解析时机。实验统一使用由管线解析器查名字的写法。

## 装载失败时先看哪条消息

两种插件加载器都会检查导出入口及其中的 API 版本。若选错库，驱动可能先报告加载失败并忽略这项请求，随后才报告方言或 Pass 未注册。只摘最后一行会遗漏最有用的线索。

插件 API 版本只描述宿主与入口交换的信息形式。库内仍会调用 MLIR 的 C++ 实现，依赖相符的符号、对象布局与构建选项。本实验在 Linux 上用同一份开发构建的头文件编译模块，让宿主提供 MLIR 符号。换一套没有导出这些符号的工具，即使打印的版本号一致也不能保证动态链接成功。这里只装载自己构建的代码，插件注册本身就在宿主进程内执行。

至此出现了第三种“版本”。文件格式版本决定怎样拆开制品，方言版本决定如何解释旧操作，插件 API 版本关系到宿主能否接受注册入口。任何一个通过，都还要看另外两者是否与当前任务有关。
