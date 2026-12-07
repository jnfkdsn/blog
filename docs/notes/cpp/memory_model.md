---
order: 8
title: C++ 并发内存模型
updated: 2026-11-24
tags: [cpp, atomic, happens-before, memory-order]
---

# C++ 并发内存模型

前置：[多线程与任务队列](/notes/cpp/concurrency)。本篇讨论哪些跨线程访问有定义，以及一个线程的写入如何安全地供另一个线程读取。

## data race 与顺序关系

不同线程对同一内存位置的冲突访问中至少有一次写，若涉及非原子访问且没有所需的 happens-before 关系，会产生 data race，属于未定义行为。线程恰好在不同时间片运行、测试几次结果正常，都不能代替同步。

建立推理链时区分：

- **sequenced-before：**单线程内部由语言规定的求值顺序。
- **synchronizes-with：**由同步操作建立的跨线程关系，例如同一 mutex 的解锁与随后获得该锁。
- **happens-before：**连接这些关系，判断前面的副作用能否安全地被后续操作使用。

这些规则规定 C++ 线程之间可观察到的执行关系，编译器再按目标实现。语义参考：[C++ 多线程执行与 data race](https://eel.is/c%2B%2Bdraft/intro.races)。

## mutex 和 join 已经建立同步

线程 A 在 mutex 下修改共享数据并解锁，线程 B 随后获取同一个 mutex 再读取，可以通过这条同步链访问数据。只在 A 中加锁而 B 不加锁则没有这条保证。

线程执行结束与成功 join 返回建立同步，因此 [线程示例](/notes/cpp/concurrency) 在 join 后读取 result，不需要额外 atomic。能用这种高层协议解决时，优先保持简单。

## atomic 保证什么

`std::atomic<T>` 为支持的类型提供原子访问与可选内存序。一个 atomic 上的修改存在修改顺序，但两个独立 atomic 不会自动合成一个事务。

```cpp
#include <atomic>

std::atomic<int> completed{0};

void count_one() {
    completed.fetch_add(1, std::memory_order_relaxed);
}
```

fetch_add 是一次读改写；分开的 load 加 store 即使各自原子，也可能丢失更新。比较交换用于“值仍为预期值才更新”，`compare_exchange_weak` 可以伪失败，常放在循环中；失败时 expected 会被写成观察到的值。

可用 `is_lock_free()` 查询原子操作是否采用无锁实现。lock-free 保证系统整体推进，wait-free 进一步要求每个操作在有界步数内完成。

## 常用内存序

| 内存序 | 核心保证 | 入门用途 |
| --- | --- | --- |
| `seq_cst` | 对 seq_cst 操作提供单一全序，并具有相应 acquire/release 语义 | 默认起点，仍需正确算法 |
| `relaxed` | 原子性和该原子对象的修改顺序；不建立其他数据的发布关系 | 独立统计计数 |
| `release` | 与读取其发布值的匹配 acquire 建立同步 | 发布已准备好的数据 |
| `acquire` | 与匹配 release 建立同步，使先前写入可用于后续读取 | 消费发布的数据 |
| `acq_rel` | 读改写同时具有 acquire/release 语义 | 需要双向顺序的 RMW 协议 |

内存序需要与操作种类匹配，例如 acquire 适用于读取一侧。入门时可先掌握 load/store 的 acquire/release，再扩展到独立 fence 等机制。

## 一次性发布示例

下面是完整 C++17 程序：payload 是非原子变量，但 release/acquire 建立了从写入到读取的 happens-before。

```cpp
#include <atomic>
#include <cassert>
#include <thread>

int main() {
    int payload = 0;
    std::atomic<bool> ready{false};
    std::thread producer([&] {
        payload = 42;
        ready.store(true, std::memory_order_release);
    });
    std::thread consumer([&] {
        while (!ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        assert(payload == 42);
    });
    producer.join();
    consumer.join();
}
```

顺序链为：写 payload → release store → 读到该发布值的 acquire load → 读 payload。acquire 读到匹配值后建立同步关系；更一般的情形涉及 release sequence，见 [C++ 原子操作顺序](https://eel.is/c%2B%2Bdraft/atomics.order)。

若把 ready 的操作都换为 relaxed，就失去保护 payload 的发布关系。此例只发布一次，producer 发布后不再修改 payload；不能简单重置 ready 并反复覆写 payload，否则还需要消费者确认和 buffer 复用协议。

这个自旋示例用于观察内存序。长时间等待可以使用条件变量或 C++20 atomic wait/notify；yield 仅向调度器让出执行机会，同步由原子操作承担。

## 常见误解

- `volatile` 不提供线程间原子性和同步，不能代替 atomic/mutex。
- 原子计数达到某个值，不一定发布其他数据；必须审查实际内存序和协议。
- shared_ptr 的计数维护不保护被管理对象的字段。
- 没有 data race 仍可能有逻辑竞争，例如“检查余额”和“扣款”分开加锁。
- 编写可移植代码时，按 C++ 内存模型建立同步，再分析编译器及目标机器如何实现它。

## 与 CUDA 同步的边界

GPU kernel、DMA 和跨 stream 的顺序需要使用 CUDA 的同步机制，并匹配 thread scope 与设备条件。[NVIDIA CUDA C++ Memory Model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)

`cp.async` 的完成等待跟踪异步搬运，block barrier 协调参与线程及可见性，两者在[异步流水线](/notes/kernels/cuda/async_pipeline)中配合使用。

## 自查与练习

- 给发布示例标出 sequenced-before 和 synchronizes-with 边。
- 解释原子 load + store 为什么不能替代 fetch_add。
- 设计双向确认后才能复用 buffer 的协议，先用 mutex 实现。
- 把无锁队列、ABA、hazard pointer 和内存回收列为后续专题；在需要之前不以它们替代可靠的有锁队列。
