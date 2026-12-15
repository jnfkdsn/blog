# 有序扫描的分层实现

固定Triton3.8.0、sm_89，源码c01b6774b1865984607d89d89d3a10833de92037。
从blog根目录、已激活GPU Python环境运行：

```bash
python examples/triton/scan/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --check --out runs/scan
```

不带--check则离线编译。--case选择一种配置；--heads设置分段起点，默认0 7 63 64 129。
六配置：连续两值、间隔128两值、单warp、反向、非交换仿射组合、分段扫描。
所有运算用有界整数，避免浮点误差遮盖顺序问题。

每组input.mlir是parser/printer清理的TTGIR；lowered.mlir来自指定原生triton-opt；kernel.ttgir/llir/ptx是完整编译产物。
report.json记录shared与通信序列、数值和设备。主机参考逐项累积仿射函数和分段和；检查所有有效输出及16元素保护区。
选定参考结果在examples/triton/results/scan/，复测写runs/。
