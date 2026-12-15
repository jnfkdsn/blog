---
order: 40
title: JIT 特化与编译缓存
---

# JIT 特化与编译缓存

一次 Python 调用携带实际张量和参数，编译器需要从中提取描述程序的部分。参数类型、编译期常量、目标和配置共同决定生成哪份代码；实际数据地址和运行时标量随后作为执行参数传入。JIT 把这两个过程接在同一个调用入口上。

## 1. 特化建立确定的编译输入

可以把 kernel 写成 `F(s,d)`：s 是编译时已知的信息，d 是每次执行才提供的数据。特化把 s 代入，生成只接收 d 的程序 `F_s`。编译器因而可以确定块形状、折叠分支，或利用对齐属性选择指令。正确性要求 `F_s` 对所有满足这份特化条件的 d 都保持原计算。

选择 s 的粒度决定收益与成本。按每个具体长度生成代码，可能化简更多尾部计算，却会产生大量版本；只按类型和少数对齐类别区分，能让更多调用共享代码，但要保留动态判断。缓存键就是这种划分的实现：凡是代码依赖的事实，都要被键或相应的有效性检查区分。下面的 binder 把这些一般问题落实成 Triton 的类型、常量和属性分类。

设函数接收 `x,y,n,BLOCK`，其中 BLOCK 标注 constexpr。编译器需要知道 x 和 y 指向哪种元素、BLOCK 的具体值、目标设备及 num_warps。它据此确定块形状、加载类型和执行配置。

下面这个复制程序贯穿参数绑定、编译与启动：

```python
@triton.jit
def copy(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, i < n, other=0.)
    tl.store(y + i, value, i < n)
```

一次调用为 `copy[(triton.cdiv(n,128),)](x,y,n,BLOCK=128,num_warps=4)`。BLOCK 决定单个 program 的静态范围，n 决定哪些位置有效，grid 决定启动多少 program。复制时真正读到的 x 元素由设备执行这份程序时取得。

n 可以作为运行时标量保留。类型、可用于特化的属性以及选项可能参与缓存键，普通参数也可能提供特化信息；判断复用时应查看固定版本如何打包参数。张量的每个元素数值通常无需参与代码选择。

### 1.1 同一次调用中的两份信息

以 `copy[(grid,)](x,y,n,BLOCK=128,num_warps=4)` 为例，编译和执行分别使用：

| 实参/选项 | 编译侧用途 | 启动时用途 |
|---|---|---|
| x、y | 指针元素类型，可能利用的对齐属性 | 本次实际设备地址 |
| n | 标量类型，按策略提取的特化属性 | 若保留为运行时参数，传入本次值 |
| BLOCK | constexpr 值，决定块形状 | 已体现在代码中 |
| num_warps | 编译配置，参与布局与资源安排 | 对应产物的启动元数据 |
| grid | 一般用于本次实例数量 | 启动的 program 网格 |

同一个实参可以同时贡献编译事实和运行时值。固定版本的 binder 会生成 specialization 项，`_pack_args` 再分出 signature、constexprs 与 attrs。因此“普通标量参数”也可能按特定属性分类，而非只有 constexpr 才能影响代码选择。

假设两次调用的 n 都保留为动态参数，类型与其他特化属性完全相同，n=100 和 n=120 就可以复用 BLOCK=128 的代码，每次执行重新计算 mask。若把 n 标成 constexpr，则这两个具体值进入编译常量，形成两份特化输入。

### 1.2 binder 提取的实际特化信息

对本机分配的 FP32 输入和输出，n=100、BLOCK=128 时，固定 3.8.0 binder 的真实结果是：

```text
x      → ('*fp32', 'D')
y      → ('*fp32', 'D')
n      → ('i32', '')
BLOCK  → ('constexpr', 128)
```

每项的第一部分描述类型或 constexpr，第二部分给出该参数的特化信息。`D` 记录可被 16 整除的属性：这里的 x/y 指针地址满足 16 字节对齐。n=100 没有这个属性，仍作为 i32 参数传入；BLOCK 的具体值 128 则用于编译。

`_pack_args` 将这些项分成三组：

| 分组 | 本例内容 | 进入 IR 后的用途 |
|---|---|---|
| signature | x/y 为 FP32 指针，n 为 i32，BLOCK 为 constexpr | 建立参数及前端对象类型 |
| constexprs | 第四个参数 BLOCK=128 | 直接参与前端求值，确定 `tensor<128x…>` |
| attrs | 第一个和第二个参数具有 `tt.divisibility=16` | 为地址分析提供对齐事实 |

实际 TTIR 的入口带有这两项对齐属性：

```mlir
tt.func public @copy(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
```

函数中保留 `%arg2`，将它 splat 后参与 mask 比较。BLOCK 没有成为设备函数的参数，128 已写入 `tt.make_range` 和块类型。

这些事实也解释了对齐为何影响后续访存优化：前端将调用侧已知的地址属性附在参数上，AxisInfo 和向量化可以继续使用它。换成 `x[1:]`，FP32 指针前进 4 字节，实际 binder 的 x 项变为 `('*fp32','')`，相应参数不再携带这项 16 字节对齐保证。

### 1.3 普通整数也可以贡献编译事实

固定版本的原生参数分类代码 [`handle_long_type`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/specialize.cc#L263)对允许特化的整数 1 有一项明确处理：

```cpp
if (specialize_value && (val == 1)) {
  return {from_borrowed_ref(constexpr_str), from_borrowed_ref(arg)};
}
```

所以本例 n=1 的项实际成为 `('constexpr',1)`，设备函数只剩 x/y 两个参数，mask 使用常量 1。n=128 则仍是 i32 参数，但其项为 `('i32','D')`，IR 为 n 附加 `tt.divisibility=16`。它保留运行时值，同时向优化提供整除信息。

| 调用中的 n | binder 项 | 编译器知道什么 |
|---:|---|---|
| 100、120 | `('i32','')` | 类型为 i32 |
| 128 | `('i32','D')` | 类型为 i32，值可被 16 整除 |
| 1 | `('constexpr',1)` | 值就是 1 |

将一个参数标为 `do_not_specialize` 可以关闭相应的值特化；数据类型仍然需要确定。取舍是减少代码版本，同时少给编译器一些已知事实。

## 2. 从函数到缓存键

Python 函数的源码及依赖函数构成程序身份，参数特化描述构成这次编译的输入身份，目标和编译选项构成实现身份。任何会改变代码的事实都应进入有效的缓存区分。

例如改变 BLOCK 会改变 make_range 与块类型；改变 num_warps 会改变线程分布；改变 x 的元素类型会改变 load 和算术。仅换一个同类型、满足相同约束的输入地址，则可继续调用同一份产物。

这也解释编译器开发时的常见误判：改了一个 Pass 但观察到相同结果，应先确认调用加载了修改后的编译器，并确认旧缓存没有掩盖新编译。构建产物路径和缓存路径都是实验的一部分。

### 2.1 进程内缓存与持久编译缓存

`JITFunction.run` 从设备对应的缓存取得 kernel，使用 binder 提供的 specialization 和 options 生成本次查找键。发生 miss 后进入编译入口，编译入口还可以从磁盘缓存读取已有阶段产物。

首次进入某个进程时，磁盘上可能已有匹配二进制。这样仍会调用编译入口，但入口可以直接读取已有产物。换编译器版本、目标或相关选项时，编译缓存的身份也要相应改变。两层缓存分别减少进程内查找后的工作和完整编译工作的重复。

测设备执行速度时先准备并执行候选，再计时后续启动；测编译成本时则明确缓存状态和实际执行的阶段。这两种计时回答不同问题。

## 3. miss 与 hit 的调用过程

```text
绑定实参 → 提取签名、常量、属性和选项 → 查找编译结果
    miss：ASTSource → 后端各阶段 → 保存代码与元数据
    hit ：取得已有代码与元数据
两条路径汇合 → 装载/取得函数句柄 → 传入本次地址与标量 → 启动
```

`warmup` 可以准备编译产物而不执行数值计算。实际执行时，grid 决定本次要启动多少程序实例；宿主参数绑定和设备调用仍然发生。缓存省去的是重复编译工作。

## 4. 沿源码追一次参数打包

[jit.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/runtime/jit.py)中的 `KernelParam` 记录参数属性，参数绑定和 specialization 生成签名，`JITFunction.run` 组织查找与调用。[compiler.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py)中的 `ASTSource` 接收签名、constexprs 和 attrs，之后生成 MLIR。

沿着 `BLOCK` 追踪：在绑定时取得 Python 值，在 ASTSource 中成为编译常量，在前端进入 `tl.arange`，最后出现在 TTIR 的静态块形状。沿着 x 追踪时则分成类型信息与本次数据指针两条路径。

### 4.1 用真实调用顺序检查复用

固定源码中的顺序是：

```python
bound_args, specialization, options = binder(*args, **kwargs)
key = compute_cache_key(kernel_key_cache, specialization, options)
kernel = kernel_cache.get(key, None)
```

取得 kernel 后，运行路径仍会整理 grid、取得 stream，并把本次绑定参数传给 launcher。编译期对象决定“使用哪份函数”，绑定实参决定“这次函数处理哪些数据”。

检查一项特化时，可连续问：binder 提取了什么；是否进入 constexprs 或 attrs；前端/Pass 在哪里使用它；改变它后哪个产物应变化。若四处连不起来，就还没有说明该项特化的实际作用。

## 5. 连续调用中的实际缓存行为

下表来自同一进程中的九次真实调用。开始时使用独立空磁盘缓存；输入和输出均足够大，调用间重置输出哨兵，第二次调用还将输入元素全部加上 1000。观察入口同时记录 binder 结果、kernel hash 和编译监听器的 `cache_hit`：

| 调用 | 相对前面改变了什么 | 观察结果 |
|---|---|---|
| `first100` | n=100，BLOCK=128，4 warps | 编译入口被调用，磁盘 miss，生成产物 |
| `new_values120` | 输入数值改变，n=120 | 进程内复用第一份 kernel；输出采用新输入数值 |
| `aligned128` | n=128，增加整数整除属性 | 产生另一份编译输入，磁盘 miss |
| `one` | n=1，进入常量特化 | 产生常量版本，设备签名移除 n |
| `shifted_pointer` | 恢复 n=100，输入改为 `x[1:]` | 输入指针对齐属性改变，磁盘 miss |
| `block256` | 原始对齐，BLOCK=256 | 块形状改变，磁盘 miss |
| `warps8` | BLOCK=128，8 warps | 编译选项改变，磁盘 miss |
| `disk_reload` | 清空此函数的进程内 kernel 缓存，恢复第一次配置 | 编译入口被调用，磁盘 hit，取得第一份产物 |
| `warmup` | 同一配置，仅请求准备代码 | 进程内 hit，未启动，输出保持哨兵 -91 |

第一、第二和第八次取得的 kernel hash 相同。第一次输出首元素为 0，第二次为 1000，说明复用代码后仍重新读取本次数据。对齐、常量或配置变化时，新增的是编译版本；数值执行遵循每次传入的地址、动态参数与 grid。

最后两行把两层缓存分开了：`disk_reload` 的监听器确实收到一次 `cache_hit=True` 的编译入口事件；`warmup` 的进程内命中没有进入该入口，也没有执行 store。原始观察见[记录](../../../../../examples/triton/results/specialization/report.json)，各次实际 TTIR 保存在同目录。

`compiler.compile` 对磁盘 hit 的处理可以在[固定源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L267)中对应起来：取得匹配的元数据后构造 `CompiledKernel`，通过 listener 报告 `cache_hit=True`；需要运行编译阶段的路径则最终报告 False。

## 6. 观察与局部修改

从 blog 根目录运行[观察入口](../../../../../examples/triton/specialization/observe.py)：

```bash
python examples/triton/specialization/observe.py
python examples/triton/specialization/observe.py --check
```

第一条离线编译 BLOCK=128/256 两份产物；第二条另外执行上表的九次 SM89 调用并核对数值和输出边界。脚本使用自己的临时磁盘缓存，结果默认写入 `examples/triton/runs/specialization/`。

1. 复制脚本，把 `copy` 的装饰器改为 `@triton.jit(do_not_specialize=['n'])`。预测 n=100、128、1 三次调用的 binder 项和编译入口事件，再用 `--check --output 自己的目录` 观察。
2. 在另一份副本中，将 `shifted_pointer` 的元素偏移从 1 改为 4。预测 x 的 `D` 属性是否保留，以及这次能否复用第一份 kernel，再运行同一入口核对。

哪些事实必须进入缓存区分？哪些参数仍要在每次启动时传入？带着这两个问题阅读[前端生成](./ast_to_ir.md)。

### 验证范围

实际记录来自 Triton 3.8.0、FP32 复制程序与 SM89，未测编译延迟和执行性能。`D`、整数 1 的特化以及缓存内部结构按此固定版本解释。使用不同参数策略、目标和编译选项时，应从当次 binder 与产物确认具体分类。
