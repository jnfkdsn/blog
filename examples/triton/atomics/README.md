# 原子更新与一次性发布

固定Triton3.8.0、sm_89，源码c01b6774b1865984607d89d89d3a10833de92037。
从blog根目录、已激活GPU Python环境运行：

```bash
python examples/triton/atomics/observe.py --check --out runs/atomics
```

不带--check则只编译。--initial设置计数器初值（练习100），不改变发布协议的ready=0初始化。

四组计数器配置：取得旧值、丢弃旧值、CTA作用域、acq_rel顺序。
多CTA测试只使用GPU作用域；CTA配置只执行单CTA。
三组发布：同kernel中producer=0/63、先单独发布再同流读取。
消费者一次尝试，无自旋；同kernel中所有消费者未就绪也是合法结果。先行发布组实际检查读取payload路径，但同时有流顺序，不能独立证明弱内存排序。

每组ttir.mlir/ttgir.mlir为清理调试位置后的真实IR；kernel.ttir/ttgir/llir/ptx为完整编译输出。
report.json记录版本、配置、每轮观察和设备。选择性读取正文摘录即可，不需要通读整个PTX。
选定结果位于examples/triton/results/atomics/；新运行写runs/。
