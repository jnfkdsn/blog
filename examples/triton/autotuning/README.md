# Autotuning

工作区根目录、Triton3.8.0 CUDA环境：

```bash
python blog/examples/triton/autotuning/observe.py
```

三项warp候选先参考校验，然后用真实Autotuner搜索；ObservedTuner仅记录_bench的配置和返回值。实际key=M/N/SX，dtype由上游追加。六次不同调用保存是否重新测量。原始形状另做六轮交替CUDA Graph测量。

- report.json：所有决定、计时、资源和状态。
- warp1/4/8：实际TTGIR/PTX。
- `--omit-m --out blog/examples/triton/runs/omit-m`：去掉行数键的局部任务。

有状态atomic探针使用两个候选、每候选三次CUDA event计时，验证无hook/reset/restore；报告记录确切结果，不用于比较这三个hook的性能。磁盘选择缓存未启用。参考结果设备RTX4060Laptop。
