---
order: 50
title: 原子操作、作用域与内存顺序
---

# 原子操作、作用域与内存顺序

多个 program 向同一个计数器累加时，需要保证每次更新都被保留。一个 program 先写数据、再通知另一个 program 读取时，还需要保证通知与数据之间的先后关系。这两类问题分别涉及**原子性**与**内存顺序**，而协议的参与范围由**作用域**规定。

Triton 将它们写入原子操作的种类、`sem` 和 `scope` 属性。lowering 需要保留这些要求，将它们落实到目标指令；同时还要处理标量副本、有效线程以及原子返回值的传播。下面从共享计数器走到数据发布，再对照真实 TTIR 和 PTX。

## 1. 原子更新与旧值

### 1.1 普通读改写会丢失更新

计数器初值为 0，两个执行者分别累加 3、5。普通 `load → add → store` 可以发生以下交错：

```text
P 读取0       Q 读取0
P 算出3       Q 算出5
P 写入3       Q 写入5
```

最终只留下 5。每个执行者内部都完成了自己的加法，但第二次写入覆盖了第一次更新。

原子加法将“取得旧值并更新”作为不可分割的读改写操作。两次更新可以串行为 `0→3→8`，也可以是 `0→5→8`。只要整数运算没有溢出，两种顺序都保留了全部增量。

### 1.2 返回的旧值可以用来分配编号

[实验 kernel](../../../../../examples/triton/atomics/observe.py)让每个 program 累加 1，并将取得的旧值写到自己的输出位置：

```python
@triton.jit
def tickets(counter, out, n, KEEP: tl.constexpr,
            SEM: tl.constexpr, SCOPE: tl.constexpr):
    pid = tl.program_id(0)
    old = tl.atomic_add(counter, 1, mask=pid < n,
                        sem=SEM, scope=SCOPE)
    if KEEP:
        tl.store(out + pid, old, pid < n)
```

若计数器从 0 开始、共有 `n` 次更新，最终值为 `n`，返回的旧值构成 `0..n-1` 的一个排列。某个 program 最先完成原子更新，就先取得编号；编号与 `program_id` 的大小顺序无关。

`mask=False` 的位置不执行更新，其返回值也不应被使用。实验同步给输出 store 加上同样的有效条件。计数器由宿主在 kernel 启动前初始化一次：初始化与累加需要有执行顺序，不能让每个并发 program 都先清零。

## 2. 顺序与作用域分别规定什么

### 2.1 `sem` 规定更新前后的内存关系

| 内存顺序 | 用于表达的关系 |
|---|---|
| `relaxed` | 保留原子读改写，适合仅汇总计数等不发布其他数据的情形 |
| `release` | 将当前执行者此前的相关写入随这次发布交给观察者 |
| `acquire` | 在观察到相应发布后，使后续读取接到这次发布建立的顺序上 |
| `acq_rel` | 一次读改写同时承担获取与发布职责 |

计数器实验只需要所有加一被保留，可以使用 `relaxed`。如果计数器还承担“前面的数据已写好”的通知职责，就需要进一步定义发布协议。

固定版本的[前端语义转换](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L974)把字符串变成 IR 枚举。未显式提供 `sem` 时，默认值是 `acq_rel`；未提供 `scope` 时默认 `gpu`。明确写出参数，有助于把代码与所需关系对应起来。

### 2.2 `scope` 规定谁在协议范围内

| 作用域 | 参与范围 | 典型情形 |
|---|---|---|
| `cta` | 同一线程块 | 一个 program 内的线程协作 |
| `gpu` | 同一 GPU 上的参与线程 | 多个普通 program 共同访问设备内计数器 |
| `sys` | 系统范围 | 在平台与共享存储支持相应原子语义时，与主机或其他设备协作 |

原子变量位于 global memory，仍然需要选择覆盖参与者的作用域。地址空间回答“数据存在哪里”，作用域回答“哪些执行者之间具有这项保证”。多个 CTA 更新同一计数器时，应使用覆盖这些 CTA 的作用域。

scope 也不决定等待方式。一个 `gpu` 原子操作完成后，其他 CTA 可能尚未执行；需要等待所有参与者的算法还必须单独安排完成协议或 kernel 边界。[PTX 内存模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model)定义了这些范围与同步关系。

## 3. 从 `atomic_add` 到真实指令

### 3.1 种类、顺序与范围进入 IR

取 `KEEP=True, SEM="relaxed", SCOPE="gpu"`，真实 [TTIR](../../../../../examples/triton/results/atomics/tickets/ttir.mlir)包含：

```mlir
%0 = tt.get_program_id x : i32
%1 = arith.cmpi slt, %0, %arg2 : i32
%2 = tt.atomic_rmw add, relaxed, gpu, %arg0, %c1_i32, %1 : (!tt.ptr<i32>, i32, i1) -> i32
%3 = tt.addptr %arg1, %0 : !tt.ptr<i32>, i32
tt.store %3, %2, %1 : !tt.ptr<i32>
```

`%2` 是更新前的计数器。`add`、`relaxed`、`gpu`、更新值与谓词都成为操作的一部分，后端可以据此选择指令。

NVIDIA [LoadStoreOpToLLVM.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L914)将这些信息传给 PTX 构造器：

```cpp
auto old = NVIDIA::emitPtxAtomicRMW(rewriter, loc, valueElemTy, rmwPtr,
                                    rmwVals, atomicRmwAttr, op.getSem(),
                                    op.getScope(), pred, vec, packed);
```

[AtomicPTXBuilder.h](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/include/TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h)把作用域、内存顺序、运算与类型拼入指令。`sm_89` 的真实产物具有以下操作符：

| 修改项 | 实际 PTX 操作符 |
|---|---|
| 默认实验：relaxed/gpu | `atom.global.gpu.relaxed.add.u32` |
| 只改 scope 为 cta | `atom.global.cta.relaxed.add.u32` |
| 只改 sem 为 acq_rel | `atom.global.gpu.acq_rel.add.u32` |

CTA 作用域配置只在单 CTA 下做数值检查；多 CTA 计数实验使用 GPU 作用域。

### 3.2 一个标量原子为什么还会使用 shared

每个 program 表达一次标量加一，而 NVIDIA 上一个 program 通常由多个线程协作执行。标量在这些线程中具有副本，lowering 用有效线程谓词选择代表执行者，避免把一次加一变成 128 次加一。

原子执行者取得旧值后，其他线程如果还要使用这份标量，需要收到同一个结果。当前路径使用 shared 暂存、CTA barrier 和重新读取完成广播。实际实验中，保留 `old` 的 kernel 报告 4 字节 shared、一次 CTA barrier。

只做计数、令 `KEEP=False` 时，旧值不再有用户。源码在已经发出原子指令后检查：

```cpp
if (op.getResult().use_empty()) {
  rewriter.eraseOp(op);
  return success();
}
```

这条分支跳过后续结果广播。实际 shared 和 CTA barrier 都变成 0，而原子加法仍然存在，两种配置最终都完成 `n` 次加一。这里消除的是**未使用旧值的传播成本**。

因此，看到原子附近的 CTA barrier，要看它保护的具体关系：本例的屏障用于 program 内传播旧值，跨 CTA 的计数原子性来自原子指令及作用域。

## 4. 发布数据与接收通知

### 4.1 跨地址关系通过通知变量连接

生产者先把 `data` 写成 37，再将 `ready` 置为 1；消费者只有看到 `ready=1` 才读取 `data`。要求的顺序是：

```text
生产者：写 data=37 → release 更新 ready=1
                              │
                   acquire 观察到这次发布
                              ↓
消费者：              acquire 读 ready → 读 data
```

原子性保护 `ready` 自身的竞争访问；release/acquire 将另一地址 `data` 的写入与读取连接起来。消费者必须观察到对应的发布或其后续原子更新链，双方的作用域也要覆盖彼此。

若 `ready` 跨轮复用，还要区分通知属于哪一轮。这里每次实验都重新初始化 `ready=0`，且只有一个生产者，避免把旧通知与新数据混在一起。

### 4.2 一次性接收的完整代码

下面是配套 kernel 的计算部分，`PRODUCER` 指定生产者的 program 编号。消费者只尝试一次：未就绪写 -1，就绪写数据，生产者自己的输出位置写 -2。

```python
pid = tl.program_id(0)
if pid == PRODUCER:
    tl.store(data, VALUE)
    tl.atomic_xchg(ready, 1, sem="release", scope="gpu")
    tl.store(out + pid, -2)
else:
    seen = tl.atomic_cas(ready, 1, 1, sem="acquire", scope="gpu")
    if seen == 1:
        value = tl.load(data)
        tl.store(out + pid, value)
    else:
        tl.store(out + pid, -1)
```

`atomic_cas(ready,1,1)` 取得旧值：旧值为 0 时比较失败，保留 0；旧值为 1 时写回 1。消费者用返回值判断是否进入读取分支，acquire 语义保留发布与读取的顺序。

真实 [TTIR](../../../../../examples/triton/results/atomics/publication_0/ttir.mlir)在生产者分支先写数据，再发出 release：

```mlir
tt.store %arg0, %c37_i32 : !tt.ptr<i32>
%2 = tt.atomic_rmw exch, release, gpu, %arg1, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
```

消费者分支则先读取通知，再根据返回值进入后续 region：

```mlir
%2 = tt.atomic_cas acquire, gpu, %arg1, %c1_i32, %c1_i32 : (!tt.ptr<i32>, i32, i32) -> i32
%3 = arith.cmpi eq, %2, %c1_i32 : i32
```

[PTX](../../../../../examples/triton/results/atomics/publication_0/kernel.ptx)中的关键操作符为 `atom.global.gpu.release.exch.b32` 和 `atom.global.acquire.gpu.cas.b32`。语义从前端属性一直保留到了目标指令。

### 4.3 实测怎样解释

实验启动 64 个 program，将生产者分别放在编号 0、63，各重复 30 次。在这次设备运行中，两种配置的消费者都先读到了未就绪，合计各 1890 次；生产者最终正确写入数据并发布通知。

这个结果符合“一次性接收”的设计：program 编号不承诺启动或完成顺序。为了同时检查收到通知后的路径，另做一组对照：先运行只有生产者的 kernel，再在同一流启动 64 个消费者。30 次运行的 1920 次接收都取得 37。

两组数据分别覆盖未就绪分支与读取数据分支。第二组还具有同一流的 kernel 顺序，不能用它单独证明弱内存条件下的 acquire/release；协议的保证需要结合源代码顺序、IR 属性与目标内存模型判断。实际测试负责检查给定输入下的实现行为。

## 5. 原子汇总的成本与算法选择

很多 program 更新同一地址时，原子单元需要协调这些冲突，吞吐可能受到热点限制。先在线程块内归约，再发出一次原子更新，可以减少全局竞争；代价是局部通信和等待。

另一种方案是每个 program 写出自己的部分和，再启动后续 kernel 汇总。它增加临时存储、显存读写和启动，却能明确安排合并结构，也便于控制浮点求和顺序。

浮点原子保留每次更新，但不同更新顺序可能产生不同舍入。应用要求可重复结果时，需要把这项要求纳入算法划分。仅将 `relaxed` 改成 `acq_rel`，仍然没有规定各 program 获得原子更新机会的先后顺序。

需要所有 CTA 都完成某一阶段的算法，还要考虑调度进展。等待者持续占用资源时，尚未运行的生产者可能无法获得执行机会。分 kernel 的阶段边界提供了直接的全局交接方式；更复杂的单 kernel 协议需要同时证明顺序与进展。

线程原子和 CTA barrier 也各有自己的访问范围。异步搬运、TMA、异步矩阵操作还涉及完成事件及 proxy 之间的顺序，随[同步分析](../analysis/synchronization.md)和相应流水章节继续展开。

## 6. 实验与练习

[实验说明](../../../../../examples/triton/atomics/README.md)提供复现入口，[报告](../../../../../examples/triton/results/atomics/report.json)保存 PTX 操作符、shared、屏障与每组数值检查。计数器检查覆盖 0、1、17、128 次更新，各重复 10 次；CTA 作用域只执行单 CTA。所有输出都检查尾部保护区。

1. 将计数器初值改成 100。先预测 `n=17` 的最终计数器和返回旧值的集合，再运行 `observe.py --check --initial 100 --out runs/atomics-initial100`。解释为什么输出按 program 编号排列时可以乱序，而排序后的集合应固定。
2. 在发布图中把 release/acquire 都改为 relaxed。哪些关于计数器或通知自身的原子性质继续成立？`data` 的写入到读取之间缺少哪条关系？直接根据协议回答，无需等待设备偶然表现出错误。

以上产物和数值检查对应 Triton 3.8.0、`sm_89`、RTX 4060 Laptop。当前没有性能测量；系统作用域与异步 proxy 的设备行为未由这些实验验证。
