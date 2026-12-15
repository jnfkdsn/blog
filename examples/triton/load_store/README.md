# 全局访存 lowering

正文：`docs/notes/compile/triton/codegen/load_store.md`。从 blog 根目录、固定 Triton 3.8.0 环境运行：

```bash
python examples/triton/load_store/observe.py
python examples/triton/load_store/observe.py --gpu
python examples/triton/load_store/observe.py --input /path/to/variant.mlir --output examples/triton/runs/load_store/variant
```

五个默认案例对照地址对齐、N 的整除事实、FP16/FP32。X 有 N 个有效元素；Y 按 tile 向上补齐。有效位置复制，尾部输出 -7。传入的指针与 N 必须满足各文件声明的 divisibility。`replicated.mlir` 是额外的16元素/32线程写入者选择案例，用 `--input` 单独观察。

默认只运行原生 AxisInfo/lowering 和 sm_89 离线编译。`--gpu` 要求匹配的 GPU，检查25个长度案例的数值、other与保护区，再对相同 FP32 数据交替计时。`gpu.json` 的带宽口径为有用读取/写入字节，未采样硬件显存流量。默认使用同一对缓冲区重复运行。

`--triton-opt` 指定原生工具；该工具生成 `lowered.mlir`，安装的 Python 编译器单独生成 `kernel.llir.txt`/PTX。修改C++后请用下面的 T2 检查器，避免把安装包产生的旧PTX当成修改结果。

## T2：原生 C++ 修改

从工作区根目录创建独立源码副本（目标目录必须尚不存在）：

```bash
python blog/examples/triton/load_store/prepare_t2.py --source upstream/triton-3.8.0 --destination artifacts/exercises/triton-t2
```

在副本的 `LoadStoreOpToLLVM.cpp` 完成 TODO：把普通访存上限收窄到64位，同时保留地址/布局约束。mask处理保持现有逻辑。按构建指南将source/build分别指向副本和新构建目录，构建triton-opt后检查：

```bash
python blog/examples/triton/load_store/check_t2.py --triton-opt artifacts/builds/triton-t2/bin/triton-opt
```

检查器只调用你提供的二进制，检查原生 LLVM dialect 内嵌的 PTX；不调用安装包代替你的 C++。默认期望64位版本，`--expect baseline`可检验原版。FP32宽访问、FP16打包、两种标量限制及store都被覆盖。作者参考在站点外保存；不填学习者TODO，不覆盖既有练习目录。
