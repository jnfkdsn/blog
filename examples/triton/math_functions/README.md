# 数学函数的三类选择

固定Triton3.8.0，sm_89，源码c01b6774b1865984607d89d89d3a10833de92037。
从blog根目录、已激活GPU Python环境运行：

```bash
python examples/triton/math_functions/observe.py --check --out runs/math-functions
```

不带--check离线编译九配置：tl.exp/libdevice.exp、exp-1/expm1、sqrt的FTZ开关、普通乘加收缩开关、显式FMA。
--tiny修改指数零附近输入，默认1e-8，练习1e-4。

input.mlir为parser/printer清理的TTIR；kernel.ttir/ttgir/llir/ptx为真实编译产物。
report.json保存选项、目标算术指令及从实际FP32输入计算的FP64参考与误差。FTZ/FMA使用有区分度的精确值，指数两路径记录误差差异；expm1作相对误差检查。所有写出检查保护区。
选择结果在examples/triton/results/math_functions，新的复测写runs目录。
未测性能；实验值域不能代替函数的全域契约。
