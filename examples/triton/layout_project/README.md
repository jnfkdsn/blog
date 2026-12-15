# 布局综合项目

输入是多个相互独立的32×32 tile；每个program执行局部转置，`valid_cols` 之后的列写0。参见 [input.mlir](./input.mlir) 和正文 `cases/project.md`。

从工作区根目录先生成两种真实编译结果：

```bash
artifacts/venvs/inductor-gpu/bin/python blog/examples/triton/layout_project/observe.py
```

`baseline` 执行 Coalesce + RemoveLayoutConversions；`without_coalesce` 保留输入布局，再执行相同 cleanup。输出在 `blog/examples/triton/runs/layout_project/`。每项保留 before/coalesced/cleaned IR、LLVM、PTX、实际工具命令和哈希。

加 `--check` 会在 sm_89 上执行24组数值与尾部保护检查。加 `--bench` 会先检查数值，再测4096个tile、满列输入，两方案交替六轮、每轮30次调用。计时重复使用输入输出，会受缓存影响；GB/s按逻辑输入和输出字节计算。选定基线见 [report.json](../results/layout_project/report.json)。

准备新的开发源码：

```bash
python3 blog/examples/triton/layout_project/prepare.py \
  --source upstream/triton-3.8.0 \
  --destination artifacts/exercises/triton-layout-project
```

按构建指南使用新source和新build路径生成工具。修改 `CoalesceUtils.cpp` 的选择规则后运行：

```bash
artifacts/venvs/inductor-gpu/bin/python blog/examples/triton/layout_project/observe.py \
  --candidate-opt artifacts/builds/triton-layout-project/bin/triton-opt \
  --out blog/examples/triton/runs/layout-project-candidate --check --bench
```

候选二进制负责真实布局Pass；安装包从候选生成的TTGIR进入LLVM lowering，保持该布局决定。这个入口评估布局Pass修改；若修改LLVM lowering，需要让对应的新实现处理后续阶段。

先解释两端访存与中间交换的成本，再提出一个有适用条件的候选。用户实现尚未提供。输入的目标、shape、stride、类型、对齐、mask位置也是测试条件；扩展这些条件时同时修改参考计算和记录。保留无收益或退化结果。
