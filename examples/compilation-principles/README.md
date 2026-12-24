# AI 编译通用原理

八组实验都可以用 Python 3.10 及以上的标准库独立开始。先进入各自目录，再按手册运行命令。

| 章节 | 手册 | 第一次运行 |
|---|---|---|
| 1–3 | [从一层模型到一段计算图](./graphs/README.md) | 在 `graphs/` 运行 `python3 layer.py`，看同一份程序怎样给两批文章打分。 |
| 4–7 | [张量计算与改写条件](./tensors/README.md) | 在 `tensors/` 运行 `python3 coordinates.py`，追踪一个分数和整行最大值怎样共同决定一格输出。 |
| 8–9 | [图改写与融合边界](./transform/README.md) | 在 `transform/` 运行 `python3 orders.py`，用写入检查可见的共享，再调换图改写规则的次序。 |
| 10–12 | [从点积到两遍扫描](./schedules/README.md) | 在 `schedules/` 运行 `python3 matrix.py`，追踪同一格在分块前后的七次更新。 |
| 13–15 | [地址、覆盖与异步交付](./storage/README.md) | 在 `storage/` 运行 `python3 views.py`，查出哪个视图和写入位置共享旧值，再追到异步复制的完成时刻。 |
| 16–17 | [多版本编译与实现选择](./versions/README.md) | 在 `versions/` 运行 `python3 dispatch.py`，复现守卫漏检，再从 FX 图生成 C 函数，检验选择保存或重算的依据。 |
| 18 | [跨调用状态与激活重算](./state/README.md) | 在 `state/` 运行 `python3 weights.py`，保留旧预测，检查打包副本是否已经失效。 |
| 19 | [稳定筛选与动态输出](./selection/README.md) | 在 `selection/` 运行 `python3 compact.py`，对照返回独立结果与借用视图，再接入多批调用者。 |

用真实系统对照时，先读各手册的版本说明。没有安装这些系统也可以逐行检查包里的原始记录。
