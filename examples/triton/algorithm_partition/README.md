# 算法划分与合法候选

Triton3.8.0，离线目标SM89。在blog根目录运行：

```bash
python examples/triton/algorithm_partition/observe.py
```

保存整行32、循环8、部分和8、合并4四个函数的实际编译产物。添加`--check`运行N=1/17/1000的三种实现，并逐项核对部分和；最后以1000个1验证BLOCK512单次加载会输出512，作为算法漏算的安全反例。未作计时，不以极小输入估计速度。

参考结果在results/algorithm_partition，临时结果在runs/algorithm_partition。前后两个kernel在同一stream依次启动。部分和数量由ceil(N/8)决定，最终合并BLOCK覆盖该数量。一般浮点输入需按合并误差设容差，本次整数值可由FP32精确表示。
