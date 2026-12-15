---
order: 20
title: 观察产物、缩减输入与定位 Pass
---

# 观察产物、缩减输入与定位 Pass

调试编译器的核心工作，是把一个外部现象变成一项可定位的内部差异。编译失败要找到第一个不满足的契约，数值错误要找到语义改变的位置，性能退化要找到多出的计算、通信或资源开销。阶段产物把这条追踪过程连接起来。

同一个症状可能来自不同阶段。例如出现额外 shared 访问，可能是初始布局选择、消费者布局要求、传播失败，也可能是目标 lowering 的通信实现。先取得变化发生的位置，再读那个位置的判断，源码阅读就有了明确目标。

## 1. 先区分四种现象

| 现象 | 首先查看 | 要回答的问题 |
|---|---|---|
| 输入解析或验证失败 | 诊断位置、操作类型、operand/result | 输入是否满足当前 IR 的契约 |
| Pass 没有产生预期改写 | 输入、实际 Pass 参数、前后 IR | 规则是否执行，成立条件是否满足 |
| kernel 结果错误 | 精确输入、首个错误位置、mask、布局与同步 | 哪个阶段改变了元素、地址或完成顺序 |
| kernel 正确但变慢 | IR/PTX、资源、时间线与重复测量 | 哪项成本增加，是否由当前修改引起 |

一次最小记录包括源码/输入IR、版本、编译目标、shape/type/stride、constexpr、warp/stage配置，以及可重建的数值输入。性能记录再加设备、预热与逐轮时间。文件位置和命令保留下来，便于别人执行相同过程。

## 2. 从一条真实类型诊断开始

把一个 `i32` program 编号直接交给标为 `i64` 的加法，输入会在运行 canonicalizer 前被拒绝：

```mlir
%id = tt.get_program_id x : i32
%zero = arith.constant 0 : i32
%offset = arith.addi %id, %zero : i64
```

[实际诊断](../../../../../examples/triton/results/tooling/debug/invalid.diagnostic.txt)包含：

```text
error: use of value '%id' expects different type than prior uses: 'i64' vs 'i32'
```

诊断指向使用位置，并标出先前的定义。这里应先统一类型或加入语义需要的类型转换；继续追 canonicalizer 内部的 Pattern 对解决问题没有帮助。

[diagnose.py](../../../../../examples/triton/tooling/diagnose.py)会生成这个错误输入并检查失败，同时运行下节的真实 Pass。它把失败作为一个预期结果保存，便于区分“工具坏了”和“测试正确拒绝不合法程序”。

## 3. Pass 未改写时，检查条件与执行顺序

[偏移输入](../../../../../examples/triton/course/offset_cases.mlir)有两个连续的 `tt.addptr`。当偏移为10和15时，Triton Combine 可以合并为25；当偏移为 `i32_max` 和1时，直接在i32中相加会溢出，原规则保留两次地址增量。

从工作区根目录输出 Pass 前后 IR：

```bash
artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  blog/examples/triton/course/offset_cases.mlir \
  --triton-combine --canonicalize --verify-each \
  --mlir-disable-threading \
  --mlir-print-ir-before-all --mlir-print-ir-after-all \
  > /tmp/offset-after.mlir 2> /tmp/offset-passes.txt
```

最终 IR 写到 stdout，Pass 调试输出写到 stderr。`--verify-each` 在变换之间检查IR；关闭多线程便于按顺序阅读打印。

这次[实际输出](../../../../../examples/triton/results/tooling/debug/output.mlir)中，两个函数分别为：

```mlir
tt.func @positive(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %c25_i32 = arith.constant 25 : i32
  %0 = tt.addptr %arg0, %c25_i32 : !tt.ptr<f32>, i32
  tt.return %0 : !tt.ptr<f32>
}

tt.func @overflow(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %c2147483647_i32 = arith.constant 2147483647 : i32
  %c1_i32 = arith.constant 1 : i32
  %0 = tt.addptr %arg0, %c2147483647_i32 : !tt.ptr<f32>, i32
  %1 = tt.addptr %0, %c1_i32 : !tt.ptr<f32>, i32
  tt.return %1 : !tt.ptr<f32>
}
```

[Pass 日志](../../../../../examples/triton/results/tooling/debug/passes.txt)显示 Combine 接收了哪份输入、产生了哪份输出，随后 canonicalizer 又处理什么。保留两次增量有明确的位宽原因，可以接到 `isAddPtrOffsetCombinable` 的合法性判断。

输出检查也应连接定义和使用。例如 FileCheck 捕获原始base与合并偏移，再检查返回值来自对应的addptr。只统计整个文件少了一条操作，无法确认哪个函数改变了、返回值是否正确。[构建指南](./source_build.md)展示了SSA捕获及一个会失败的输出检查。

## 4. 从 Python 编译取得可重放的输入

完整编译时，TTIR、TTGIR、LLVM和PTX阶段输出可以先指出差异发生在哪一层。继续定位单Pass时，需要该层的实际输入与Pass顺序。

固定版本的 [PassManager 绑定](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/ir.cc#L1881)读取 `MLIR_ENABLE_DUMP` 并启用IR打印；`TRITON_REPRODUCER_PATH` 会保存各次PassManager调用的输入和pipeline。其运行入口还会为失败配置局部reproducer。

配套脚本离线编译一个128元素的加一kernel：

```python
@triton.jit
def add_one(X, Y):
    i = tl.arange(0, 128)
    tl.store(Y + i, tl.load(X + i) + 1)
```

从工作区根目录运行：

```bash
artifacts/venvs/inductor-gpu/bin/python \
  blog/examples/triton/tooling/dump_kernel.py \
  --out blog/examples/triton/runs/tooling/python --dump \
  2> /tmp/triton-python-passes.txt
```

`--dump` 在导入Triton前设置打印、reproducer和 `TRITON_ALWAYS_COMPILE=1`，并使用独立cache。这样观察的是本次编译，不会因为命中缓存而跳过需要检查的过程。

实际生成了三份输入：`reproducer.make_ttir.repro.mlir`、`reproducer.make_ttgir.repro.mlir`、`reproducer.make_llir.repro.mlir`，分别包含该段开始时的模块和完整Pass配置。可以直接交给同版本工具重放：

```bash
artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  blog/examples/triton/runs/tooling/python/reproducer.make_ttir.repro.mlir \
  --run-reproducer
```

三份输入已分别重放成功，[记录](../../../../../examples/triton/results/tooling/debug/replay.json)保存退出状态，选定的[TTGIR段输入](../../../../../examples/triton/results/tooling/debug/reproducer.make_ttgir.repro.mlir)可直接阅读。源码中的dump配置会输出Pass前输入，并在失败时打印相应结果；需要成功路径的逐Pass前后对照时，可在原生工具上使用上一节的打印参数。

## 5. 缩减时保留触发原因

最小输入应只保留足以触发差异的结构。先去掉无关输出和运算，再缩小shape、循环次数或使用者数量；每次缩减后都重新检查原现象。

| 原问题依赖 | 缩减时必须保留 |
|---|---|
| 整数溢出 | 位宽与极值关系 |
| mask尾部 | 不满块的范围和对应other值 |
| 跨warp转换 | layout编码、线程分工与必要shape |
| 跨轮复用 | 循环回边、缓冲槽与读写次序 |
| 多使用者阻止传播 | 阻止改写的外部使用 |

例如把溢出例改为10和15，虽然文件更容易读，却已经变成允许合并的另一种情况。把跨warp布局改成所有元素都在线程内，也会消除需要定位的通信路径。

Pass之间有前置关系时，先保存可疑Pass的实际输入。若只在组合pipeline中复现，就逐步缩短Pass前缀，确定哪一步首次引入变化；从这份输出继续缩减，保留当前层要求的类型和属性。

## 6. 结果错误与性能退化怎样分开追踪

数值错误先检查输入契约，再定位第一个错误元素。使用随行列变化的数据和非整块尺寸，能区分转置错位、广播错误和mask遗漏。对同步或复用问题，增加循环次数与重复运行，并对照数据的生产、使用、覆盖时刻。

性能退化则保留数值正确的对照，先找多出的转换、访问、spill或调用。比如[综合项目](../cases/project.md)中，省去布局转换的方案减少shared访问，却增加了global标量指令；真正时间由这两种成本共同决定。对照TTGIR、PTX、资源和重复计时，可以逐步判断原因。硬件计数器再用于检验事务量、缓存或等待的具体假设。

每次修改同时记录实际工具路径。新的 `triton-opt` 可以改变单Pass结果，Python仍可能加载原安装扩展。[环境核对脚本](../../../../../examples/triton/tooling/inspect_environment.py)给出两者的身份；[局部修改指南](./local_changes.md)说明怎样让测试明确使用修改版。

## 7. 两项练习

1. 在临时副本中把偏移改成 `2147483646 + 1` 和 `2147483647 + 1`，预测Combine结果，再对照Pass日志与源码条件。保留输入、输出和判断理由。
2. 将加一kernel的块大小由128改成256，重新生成reproducer，找出形状与初始布局首次出现变化的位置。选择其中一个阶段用原生工具重放，解释输入、pipeline和输出之间的关系。

当前配套检查覆盖类型拒绝、Combine合法性、真实打印与三个阶段重放，均在CPU编译器侧运行。设备数值或性能问题需要在对应设备上追加验证。
