# Shared 布局、地址与实际指令

观察四种SwizzledShared编码。`mapping.csv`经原生Shared→LinearLayout及逆映射产生，包含元素偏移、FP32字节偏移及FP32/FP16 bank模型；后者仅为地址推导。

完整Gluon复制kernel固定寄存器写入/读取布局，仅改变shared编码。它保存完整IR、LLVM、PTX和shared指令摘录。配套文章说明线程位置→逻辑坐标→shared地址的组合。

从blog根目录、Triton3.8.0环境运行：

```bash
python examples/triton/shared_layout/observe.py
python examples/triton/shared_layout/observe.py --check
python examples/triton/shared_layout/observe.py --per-phase 2 --output examples/triton/runs/shared_layout_phase2
```

默认输出`examples/triton/runs/shared_layout/`，选定结果在`../results/shared_layout/`。`--check`需要CUDA GPU，使用sm_89编译产物，检查四种矩阵尺寸及输出保护区；没有性能或硬件计数器测量。`bank_f16`来自同一元素地址映射，实际设备kernel为FP32。
