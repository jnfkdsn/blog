---
order: 4
title: STL、算法与非拥有视图
updated: 2026-11-24
tags: [cpp, stl, containers, views]
---

# STL、算法与非拥有视图

前置：[所有权](/notes/cpp/ownership)。日常所说的 STL 常泛指标准库中的容器、迭代器、算法等。本篇按访问模式、生命周期和成本组织。

## 常用容器怎么选

| 类型 | 常见用途 | 成本与限制 |
| --- | --- | --- |
| `array<T, N>` | 固定大小元数据 | 元素内嵌，N 在编译期确定 |
| `vector<T>` | 动态连续序列 | 随机访问 O(1)，尾部追加摊销 O(1)，中间插删 O(n) |
| `deque<T>` | 两端增长的序列 | 两端插入 O(1)，通常采用分段存储 |
| `list<T>` | 已持有迭代器的节点插删 | 节点分配与指针追逐成本；按值寻找位置仍 O(n) |
| `unordered_map<K,V>` | 按 key 查任务或缓存项 | 查找平均 O(1)、最坏 O(n)，需要合适的 hash/equality |
| `map<K,V>` | 有序遍历、范围查找 | 查找和插入 O(log n) |
| `priority_queue<T>` | 优先级调度 | top O(1)，push/pop O(log n)，不提供任意项更新接口 |
| `string` | 拥有字符串 | 不要依赖特定实现的小字符串优化阈值 |

默认先考虑 vector，只有具体访问需求再选择更复杂的结构。复杂度不能替代测量：节点分配、缓存局部性、key 长度和锁竞争可能主导耗时。

## size、capacity 与插入

```cpp
#include <vector>

std::vector<int> make_ids() {
    std::vector<int> ids;
    ids.reserve(4);       // 预留存储，不创建元素，size 仍是 0
    ids.push_back(7);
    ids.resize(4, -1);    // 创建后续元素，size 变为 4
    return ids;
}
```

`reserve(4)` 增加容量，size 仍为零，此时 `ids[0]` 越界。`operator[]` 要求调用方保证范围，`at()` 会检查并抛出异常。emplace_back 在元素位置构造对象，容量不足时仍需扩容和迁移已有元素。

unordered_map 的 `operator[]` 会为缺失 key 插入默认值；查询可用 find 或 C++20 contains。try_emplace 在 key 缺失时构造值，但调用参数表达式会先求值。

## 迭代器和借用何时失效

| 操作 | 关键失效规则 |
| --- | --- |
| vector 重分配 | 所有元素指针、引用和迭代器失效 |
| vector 无重分配的尾部插入 | 已有元素引用和迭代器保留，旧 end 失效 |
| vector erase | 被删位置及其后的迭代器和引用失效 |
| unordered_map rehash | 迭代器失效，已有元素的指针和引用保留 |
| map/list erase | 指向被删元素的借用失效，其他元素通常保持有效 |

各容器分别规定迭代器和指针失效条件。多线程使用时，还需要检查并发访问规则。

## 算法与比较器

```cpp
#include <algorithm>
#include <numeric>
#include <vector>

int positive_sum(std::vector<int> values) {
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](int x) { return x <= 0; }), values.end());
    std::sort(values.begin(), values.end());
    return std::accumulate(values.begin(), values.end(), 0);
}
```

示例假设总和不溢出 int。`remove_if` 先移动保留元素并返回逻辑终点，erase 才真正缩短容器。`accumulate` 的初始值决定累加类型；浮点累加用 `0.0f` 或 `0.0`，不要误用整数 `0`。

`sort` 比较器必须满足严格弱序，不能写 `a <= b`；浮点 NaN 也会影响比较前提，需要明确处理策略。`lower_bound` 要求范围按对应比较关系分区，通常先排序；找到的是插入位置，是否等于目标还需判断。

## 非拥有视图

`string_view`（C++17）保存字符范围，`span<T>`（C++20）保存连续元素范围。它们不拥有、不释放，也不延长底层数据生命。复制视图只复制描述信息。

```cpp
#include <string_view>

bool is_cuda(std::string_view name) {
    return name == "cuda";
}
```

string_view 借用字符串存储，长期保存时要保证原数据存活。`data()` 返回起始地址，使用接受零结尾字符串的 C API 前还需确认结尾条件。

C++20 示例：

```cpp
#include <span>

float sum(std::span<const float> values) {
    float result = 0;
    for (float x : values) result += x;
    return result;
}
```

`span<const T>` 提供只读元素，`const span<T>` 固定视图对象而允许修改 T 元素。访问需要保证索引有效；带 stride 的 tensor 还需要额外布局信息。

LLVM 的 `StringRef`、`ArrayRef` 同样强调借用，`SmallVector` 则拥有元素并提供内嵌容量；阅读接口时先分清这两类。[LLVM Programmer’s Manual](https://www.llvm.org/docs/ProgrammersManual.html)

## 常用值类型与回调

`optional<T>` 表达有值或空值，`variant<A,B>` 保存有限类型之一，`pair/tuple` 组合多个值。需要详细错误原因时，可选择额外携带错误信息的返回类型。

`std::function` 对回调做类型擦除，可能分配，调用也存在间接开销；C++17 要求目标可复制。模板回调更容易内联但增加实例化。选择应由 API 需求和测量决定。

## 自查与练习

- 分别设计按 ID 查询任务、FIFO 等待队列和优先级任务队列。
- 解释为什么 reserve 后不能按 capacity 下标写元素。
- 找出一个保存临时字符串视图的悬空问题。
- 比较预留容量前后的分配次数，而不只看单次运行耗时。

容器契约参考：[vector 修改操作](https://eel.is/c%2B%2Bdraft/vector.modifiers)、[无序关联容器要求](https://eel.is/c%2B%2Bdraft/unord.req)、[string_view](https://eel.is/c%2B%2Bdraft/string.view)。
