---
title: NVVM 目标属性、设备序列化与 PTX 镜像
description: 区分目标选择、操作转换与设备对象，在 gpu.binary 和宿主常量中认出同一份 PTX。
keywords: NVVM、NVPTX、gpu.binary、gpu.object、TargetAttrInterface、设备序列化、PTX、cubin
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import ImagePath from './ImagePath.vue'
</script>

# NVVM 目标属性、设备序列化与 PTX 镜像

在一份宿主目标文件里搜索 `exchange_kernel`，可能同时找到一串 PTX 代码、一小段入口名字，却找不到可让 x86 链接器直接调用的同名函数。这正是本实验期待的结果。我们要追踪两样东西，设备程序的内容，以及宿主用来选择它的符号。

## 指定设备与改写设备操作

从原版抽离结果作两个独立观察。第一份只运行 `--nvvm-attach-target="chip=sm_80 features=+ptx70"`。在[目标注解](../../../../../examples/mlir/tensor-compiler/device/results/target.mlir)里，`gpu.module` 上增加 `#nvvm.target`，主体中仍有 `gpu.barrier`。附着目标为后续序列化给出配置，本身没有展开每个操作。

第二份从同一起点转换控制流和核函数。读 [NVVM 结果](../../../../../examples/mlir/tensor-compiler/device/results/nvvm.mlir)，沿 `ctaid.x`、`ntid.x` 和 `tid.x` 可以重新拼出 $4b+t$。这里组宽由特殊寄存器给出，`known_block_size` 还记着启动约定。设备侧的 `nvvm.barrier0` 正好落在对地址空间 3 的写和读之间。这个观察仍保留可分析的操作。

<ImagePath />

## 什么时候从操作变成字节

真正交付的路径重新从抽离结果出发。实验用[固定版预设管线](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/GPU/Pipelines/GPUToNVVMPipeline.cpp)，把设备侧转换、目标代码生成和宿主侧的准备工作组合起来。

```sh
mlir-opt results/exchange-outlined.mlir \
  --gpu-lower-to-nvvm-pipeline="cubin-chip=sm_80 cubin-features=+ptx70 cubin-format=isa opt-level=2"
```

[模块转对象的变换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/GPU/Transforms/ModuleToBinary.cpp)按设备模块的目标请求序列化。在[转换结果](../../../../../examples/mlir/tensor-compiler/device/results/exchange-binary.mlir)中找 `gpu.binary @exchange_kernel`，它仍占着那个符号的位置。里面有一份 `gpu.object`，携带目标、优化级别和汇编字符串。先前的 `gpu.func` 已不再作为嵌套操作供遍历。想改变线程分工，最好在丢掉这一层结构以前完成。

这里的选项名都带 `cubin`，决定对象格式的却是 `cubin-format=isa`。打开[解码出的文本](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ptx)，可以读到 `.version 7.0`、`.target sm_80` 和 `.visible .entry exchange_kernel`。本例得到的是 PTX，需要由后续工具或驱动继续编译。

## 同一份 PTX 的两个去向

一边用 `ptxas -arch=sm_80` 单独组装，检查汇编器能否为指定目标生成 cubin。另一边把含 `gpu.binary` 的整个模块交给 `mlir-translate --mlir-to-llvmir`。在[宿主 IR](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ll)的开头，`@exchange_kernel_bin_cst` 保存带终止零的 PTX 字符串，另一个常量保存核函数名。宿主代码把前者交给 `mgpuModuleLoadJIT`，再用后者查找入口。

两条路径到此分开。把离线 cubin 挪走不会改变已经嵌在宿主里的 PTX。反过来，离线汇编成功也不能预先保证另一台机器的驱动能接收这份 PTX。后面会在装载现场把真正传入的内容与独立解码出的文本比较。
