# 块级模型的两个完整程序

在blog根目录、Triton3.8.0环境运行：

```bash
python examples/triton/program_model/observe.py
```

保存add4和max8的真实TTIR/TTGIR/LLVM/PTX，目标SM89。离线编译不需要GPU。`--check` 在匹配的SM89设备运行4种长度的加法和全负数行最大值，检查额外输出保护区。默认临时结果进入runs/program_model；已选择的参考结果在results/program_model。
