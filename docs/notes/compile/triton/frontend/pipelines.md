---
order: 70
title: Pass 顺序与阶段交接
---

# Pass 顺序与阶段交接

Triton 编译器逐步回答三个问题：块里的计算怎样表达，哪些线程持有哪些值，以及这些线程最终执行什么指令。一次编译包含多个阶段，每个阶段内部又运行一组 Pass。**阶段负责交出一种可继续处理的表示，Pass 负责在这份表示上完成具体的分析、选择或改写。**

例如，TTIR 到 TTGIR 的阶段先为块值加上线程布局；Coalesce 根据地址连续性改选访存布局；布局传播再协调生产者与消费者。它们共同生成这一阶段的最终 TTGIR。理解这种组织方式，就能把一个优化放回整条编译链，知道应该比较哪两份 IR。

## 1. 编译阶段的输入与输出

NVIDIA 后端的主链如下。箭头表示将当前产物交给下一个生成函数；框内列出该阶段的主要工作。

```text
Python AST → 初始 TTIR
                │
                ▼
make_ttir   内联、规范化、块运算组合、CSE
                │ 优化后的 TTIR
                ▼
make_ttgir  初始线程布局 → 访存/矩阵布局选择
            → 布局协调 → 循环调度与流水 → 清理
                │ 优化后的 TTGIR
                ▼
make_llir   片上存储分配与同步 → 操作 lowering
            → LLVM dialect → LLVM IR → LLVM 优化
                │ LLVM IR
                ▼
make_ptx    LLVM NVIDIA 目标代码生成
                │ PTX
                ▼
make_cubin  ptxas 汇编与目标资源分配
                │ cubin
                ▼
运行时装载、准备参数、启动 kernel
```

这些阶段的交接可以从表示中直接看出来：

| 产物 | 已经表达的内容 | 后续要解决的问题 |
|---|---|---|
| TTIR | 每个 program 的块形状、计算、指针、mask、控制流 | 块元素如何分给线程 |
| TTGIR | 线程布局、布局转换、片上存储操作、循环实现 | 每个线程执行哪些标量/向量指令，通信怎样落实 |
| LLVM IR | 指针计算、线程局部值、低层控制流和目标操作 | 目标指令选择、指令调度等后端处理 |
| PTX | NVIDIA 虚拟指令、虚拟寄存器和存储空间 | 生成目标 GPU 的机器代码 |
| cubin | 可由驱动装载的目标二进制 | 运行时传参和启动 |

这里的 TTIR、TTGIR 是整份 MLIR 模块的阶段名称；模块内部同时使用 `arith`、`scf`、Triton 等方言。阶段名称描述当前程序已经作出了哪些实现选择。

### 1.1 阶段表怎样驱动编译

[后端的 `add_stages`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L598)把阶段名关联到生成函数。Triton DSL 对应的两项注册是：

```python
stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
```

后面继续注册 `llir`、`ptx`、`cubin`。`src` 是上一阶段的模块或文本，`metadata` 在各阶段之间传递线程数、shared memory 用量等信息，`options` 包含 `num_warps`、`num_stages` 等编译配置。

[公共编译入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L292)依注册顺序执行：

```python
for ext, compile_ir in list(stages.items())[first_stage:]:
    next_module = compile_ir(module, metadata)
    ir_filename = f"{file_name}.{ext}"
```

随后保存产物，并把 `next_module` 交给下一阶段。因此平时看到的 `kernel.asm['ttgir']` 对应 **`make_ttgir` 整阶段结束后的模块**。想看 Coalesce 刚执行完的样子，需要在这个函数内部设置检查点。

## 2. 一个阶段内部怎样运行 Pass

生成函数建立 MLIR PassManager，按顺序添加 Pass，最后运行。`make_ttir` 的核心部分是：

```python
passes.common.add_canonicalizer(pm)
passes.ttir.add_combine(pm)
passes.ttir.add_reorder_broadcast(pm)
passes.common.add_cse(pm)
passes.common.add_symbol_dce(pm)
passes.ttir.add_loop_unroll(pm)
pm.run(mod, 'make_ttir')
```

这里可以沿数据变化理解顺序：规范化先整理局部形式，Combine 识别可合并的块运算，broadcast 整理改变表达式结构，CSE 再消除形成的重复计算。循环展开随后把循环体复制为具体计算，也为后面的阶段提供新的优化机会。

`add_*` 只把 Pass 加入队列；`pm.run` 才依次处理模块。每个 Pass 在当前 IR 上匹配操作并执行自己的变换。例如，模块没有矩阵乘时，矩阵加速规则就没有对应的 `dot` 可以改写。

PassManager 还管理分析的使用与失效。一个变换修改了 IR，后续分析需要与新的定义、使用关系和控制流保持一致。这也是实验时保存每一步实际模块的重要原因：后面的判断所依据的是前一步的结果。

## 3. TTIR 到 TTGIR：先建立布局，再协调布局

`make_ttgir` 前部的真实注册顺序如下：

```python
passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", opt.num_warps, 32, opt.num_ctas)
passes.ttgpuir.add_coalesce(pm)
passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
nvidia.passes.ttnvgpuir.add_plan_cta(pm)
passes.ttgpuir.add_remove_layout_conversions(pm)
passes.ttgpuir.add_optimize_thread_locality(pm)
passes.ttgpuir.add_accelerate_matmul(pm)
passes.ttgpuir.add_remove_layout_conversions(pm)
passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
```

这几步解决的是接续的问题：

1. **初始转换**给 tensor 类型附加 encoding，并连接需要不同布局的操作。现在每个块元素都有线程分工，后续 Pass 才能比较布局。
2. **Coalesce**利用地址分析选择 load/store 的布局，使相邻线程及线程内的值适合连续访存。操作两侧可能因此产生新的 `convert_layout`。
3. **布局传播与转换消除**从这些要求出发重写生产者，减少布局之间的往返；保留下来的转换表示仍需解决的分布差异。
4. **线程局部性与矩阵实现选择**继续改变计算分工。矩阵加速为 `dot` 选择矩阵指令所需的结果和操作数布局。
5. **再次协调布局**处理矩阵选择之后的新关系，随后优化 dot 的操作数准备。

中间的 `f32_dot_tc` 和 `plan_cta` 分别处理对应的矩阵实现、CTA 规划；是否改写取决于输入操作与目标。完整顺序保留在[实际 Pass 列表](../../../../../examples/triton/results/pipelines/transpose/ttgir_passes.txt)中。

### 3.1 为什么布局清理出现多次

第一次布局清理拿到的是“初始布局经过访存选择”的模块。矩阵加速之后，`dot` 的输入可能又要转换为矩阵片段布局，第二次清理才能沿新的使用关系调整上游计算。

因此，两个同名 Pass 面对的是两份不同的程序。类似的关系也出现在循环处理中：流水展开创建新的循环携带值、地址表达式和条件，后面的 CSE 与规范化继续整理这些新操作。

这样组织的代价是额外的编译时间，收益是允许每个专门 Pass 先完成自己的选择，再由通用清理规则协调。判断一次重复清理是否值得保留，要看它收到的输入和实际删改的操作。

## 4. 用真实检查点跟踪一次布局选择

考虑一个 `32 × 32` 块，源、目标各有 1024 个 `f32`，起始地址按 16 字节对齐。逻辑计算是：

```text
Y[32*i + j] = X[i + 32*j]，当 j < valid_cols
Y[32*i + j] = 0，          其余位置
```

输入按列方向连续，输出按行方向连续。两端都希望获得连续访存，但偏好的线程分工不同。[完整 TTIR](../../../../../examples/triton/pipelines/transpose.mlir)用下面几步表达这个关系：

```mlir
%read_col = arith.muli %cols, %stride : tensor<32x32xi32>
%read_offset = arith.addi %rows, %read_col : tensor<32x32xi32>
%write_row = arith.muli %rows, %stride : tensor<32x32xi32>
%write_offset = arith.addi %write_row, %cols : tensor<32x32xi32>
```

`%rows`、`%cols` 分别来自行列 range 的广播，`%stride` 为 32。后面按两个 offset 构造指针，加载后写回。

对同一个输入保存四个检查点，再执行完整后端，实际得到：

| 检查点 | 已执行的工作 | `ttg.convert_layout` 数量 |
|---|---|---:|
| P0 | TTIR 转初始 TTGIR | 6 |
| P1 | 加上 Coalesce | 12 |
| P2 | 加上 F32DotTC、PlanCTA | 12 |
| P3 | 加上第一次布局清理 | 1 |
| 阶段终点 | 完整 `make_ttgir` | 1 |

P0 已经有转换，因为初始转换器要连接一维 range、slice 布局、二维广播和计算。例如 [P0 的片段](../../../../../examples/triton/results/pipelines/transpose/p0_initial.mlir)是：

```mlir
%0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked2>
%1 = ttg.convert_layout %0 : tensor<32xi32, #blocked2> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
%2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<32x1xi32, #blocked3>
```

一维 `%0` 原本有自己的 Blocked 布局。为了扩展成二维值，转换器先让它符合目标二维布局的 slice。这里的转换来自建立可连接的起始表示。

Coalesce 接着调整访存操作，并在原有数据流与新布局之间接入转换，所以 P1 的数量增加。第一次布局清理则把合适的布局传播到地址计算和广播中，消掉大部分连接。

### 4.1 剩下的一次转换承担什么工作

[P3 的结果](../../../../../examples/triton/results/pipelines/transpose/p3_cleanup.mlir)保留两种布局：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
```

`#blocked` 沿第 0 维分配连续值，适合输入的 `i + 32*j`；`#blocked1` 沿第 1 维分配连续值，适合输出的 `32*i + j`。核心数据流变为：

```mlir
%23 = tt.load %18, %22, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
%24 = ttg.convert_layout %23 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
tt.store %19, %24 : tensor<32x32x!tt.ptr<f32>, #blocked1>
```

这里，读取和写入各自保留合适的布局，中间交换元素的持有线程。完整后端编译得到 4096 字节 shared memory，用于落实这次分布变化。转换的地址和同步细节见[布局转换](../layouts/conversions.md)。

再把源地址改成和目标一致的 `32*i + j`，其他条件不变，[行连续输入](../../../../../examples/triton/pipelines/row_major.mlir)得到：

| 检查点 | P0 | P1 | P2 | P3 | 最终 TTGIR |
|---|---:|---:|---:|---:|---:|
| 布局转换数 | 5 | 11 | 11 | 0 | 0 |

完整编译的 shared memory 为 0。读写可以采用同一分布，清理规则把整个地址与数值链协调到一起。

这两组结果说明了优化之间的因果：Coalesce 先改善局部访存选择，布局传播再决定这些选择怎样共同实现。中途增加的转换可能被后续传播吸收；最终保留的通信要继续由 lowering 和存储分配落实。

## 5. 后续循环处理与目标 lowering

布局和计算分工逐渐确定后，后端开始处理循环中搬运与计算的相对时序。固定版本的 SM8x/SM9x 路径包含循环整理、LICM、延迟分配、循环调度和流水展开。调度形成阶段安排，展开把安排变成带预取、等待和循环携带值的程序，随后再次清理布局和重复计算。

这些工作依赖操作种类与循环结构。上面的复制函数没有循环和矩阵运算，因此完整阶段仍保留与 P3 相同的一次跨布局转换。带 `dot` 的循环会走到更多规则，适合在矩阵与流水章节逐项观察。

`make_llir` 接着把剩余抽象操作转成线程可执行的低层程序。其中有一条很具体的依赖：

```text
确定通信与临时存储需求
          ↓
分配 shared memory，确定可复用区间和地址
          ↓
插入/落实相应同步与目标操作
          ↓
TritonGPU 操作转换为 LLVM dialect
          ↓
翻译为 LLVM IR，链接需要的设备函数并执行 LLVM 优化
```

跨 warp 转换需要 shared 地址，后续低层访存指令使用这些地址；若仍缺少分配信息，操作 lowering 就无法生成完整的通信代码。这个顺序把前面“需要通信”的决定接到了真正的存储与指令。

保存的 `.llir` 位于 LLVM 优化之后。想观察 `llvm.extractvalue`、打包聚合等刚转换出来的结构，可以像[线程局部 lowering](../codegen/local_values.md)那样运行原生局部 Pass，再与完整 LLVM 产物比较。

### 5.1 目标架构如何改变 Pass 队列

后端按 `capability` 选择实现路径。SM8x/SM9x 路径与 SM10x 及以后路径，在 TMEM、warp specialization、流水展开后的处理上存在差异；部分 TMA 相关处理从 SM9x 路径加入。目标选项同时影响规则能匹配的操作和最终指令。

因此，实际队列应从目标对应的 `make_ttgir`、`make_llir` 取得。观察脚本保存的 [TTGIR 队列](../../../../../examples/triton/results/pipelines/transpose/ttgir_passes.txt)与 [LLVM 转换队列](../../../../../examples/triton/results/pipelines/transpose/llir_passes.txt)来自 SM89 后端实际构造的 PassManager。

## 6. 从哪一个阶段进入编译

调试时经常直接编译 `.ttir` 或 `.ttgir` 文件。公共入口对此有专门处理：

```python
first_stage = list(stages.keys()).index(src.ext)
# when the source is an IR file, don't apply the passes related to this stage. This makes it easier to write IR level tests.
if ir_source:
    first_stage += 1
```

输入文件被视为对应阶段的完成产物。例如传入 `.ttgir` 后，从 `make_llir` 开始；已经写定的布局会直接进入目标 lowering。这样可以单独研究 load/store 指令选择，而保留测试中指定的布局。

三种观察方式因此各有用途：

| 入口 | 接下来执行什么 | 适合检查什么 |
|---|---|---|
| DSL 编译 | AST 生成初始 IR，然后运行后端各阶段 | 一个源程序实际经过完整编译后的结果 |
| `.ttgir` 交给公共 `compile` | 从下一阶段进入 | 给定布局如何 lowering |
| 原生 PassManager / `triton-opt` | 明确列出的 Pass | 某一规则怎样改变指定 IR |

本篇脚本显式调用后端阶段函数，从输入 TTIR 运行 `make_ttir` 到 cubin；另外重放 `make_ttgir` 的前缀，取得 P0–P3。完整编译负责确认最终产物，前缀重放负责定位变化。

## 7. 观察与练习

在 blog 根目录，用安装了 Triton 3.8.0 的 Python 执行：

```bash
python examples/triton/pipelines/observe.py \
  --input examples/triton/pipelines/transpose.mlir \
  --output examples/triton/runs/pipelines-transpose
python examples/triton/pipelines/observe.py \
  --input examples/triton/pipelines/row_major.mlir \
  --output examples/triton/runs/pipelines-row-major
```

脚本离线运行真实后端，保存阶段产物、阶段内检查点、Pass 列表和共享存储用量。对照 `p0_initial.mlir`、`p1_coalesce.mlir`、`p3_cleanup.mlir`，找到 load、store 以及中间数值的 encoding；再用 `final_ttgir.mlir` 确认最终保留的分布。

1. 对比两组 P0 中 range 到二维值的连接。选择其中一条 `convert_layout`，追踪它在 P3 中的去向：是保留下来，还是由生产者直接生成所需布局？
2. 将转置输入的读地址改为 `32*i + j`，写地址改为 `i + 32*j`。先预测读写偏好布局的变化，再运行同一个脚本，比较 P3 和完整阶段的转换数、布局与 shared memory 用量。

## 8. 版本与验证范围

本篇使用 Triton 3.8.0，源码固定为 `c01b6774b1865984607d89d89d3a10833de92037`，目标 SM89、4 warps、`num_stages=1`。两组输入都完成原生阶段转换及 PTX/cubin 离线编译；结果见[转置记录](../../../../../examples/triton/results/pipelines/transpose/report.json)与[行连续记录](../../../../../examples/triton/results/pipelines/row_major/report.json)。本篇未运行 GPU 数值或性能测试。不同输入、目标和选项可能触发不同规则，具体实现以固定源码与对应产物为准。
